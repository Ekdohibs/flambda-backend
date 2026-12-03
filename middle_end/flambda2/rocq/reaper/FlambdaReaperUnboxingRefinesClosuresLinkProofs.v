(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of FlambdaReaperUnboxingRefinesClosuresLinkSpec.v.

   Every call of a term of [repr_expr_g] has the property of its calls
   ([g_calls_P], by the induction of
   FlambdaReaperUnboxingRefinesClosuresUpProofs.g_within_g); a call of
   unknown arity of [repr_call_u] avoids [up] ([call_u_link]), so the link
   holds of it. The converse is
   FlambdaReaperUnboxingRefinesClosuresUnknownProofs.repr_upx_link_within_up.

   The calls of [live_calls] have the edges of a call
   (FlambdaReaperFlowProofs.apply_edges) in a context outside code or in
   code that is used ([live_calls_edges], from the edges of the unit,
   FlambdaReaperFlowProofs.traverse_unit_facts). At such a call of unknown
   arity, the rules of FlambdaReaperGraphSpec.closed carry the use of the
   witness of the call to the call witness of unknown arity of each source
   of the callee ([unknown_call_chain]), and its any source to the
   arguments ([unknown_any_source_chain]). The examples are computed on
   their goals; a hypothesis on the counterexample of round cf10 is
   rewritten with equations computed on goals ([closed_calls],
   [closed_no_source_54]). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesClosuresOverSpec
  FlambdaReaperUnboxingRefinesClosuresParamsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec.
From OxCamlFlambda2 Require FlambdaReaperFixFailsSpec FlambdaReaperFlowProofs
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresUnknownProofs FlambdaMapProofs
  FlambdaReaperSolutionProofs FlambdaReaperCallingConventionsSpec
  FlambdaReaperCallingConventionsProofs FlambdaReaperLeastProofs.
Import ListNotations.

(* ======================================================================== *)
(* The calls of a term of the fragment                                      *)
(* ======================================================================== *)

Section Calls.

Variable F : FlambdaReaperGraphSpec.facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable changed : list (node * closure_repr).
Variable my_closures : finite_map variable.
Variable nr : code_id -> bool.
Variable up : code_id -> bool.
Variable cp : finite_map (list decision * bool) -> apply_expr -> bool.
(* A property of calls that the calls of the fragment have. *)
Variable P : apply_expr -> Prop.
Hypothesis cp_P : ∀ C ap, cp C ap = true -> P ap.

Local Abbreviation g_expr kinds C e :=
  (repr_expr_g F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr up cp kinds C e).

Definition calls_P (l : list apply_expr) : Prop := ∀ ap, ap ∈ l -> P ap.

Lemma code_calls_P (id : code_id) (c : code) :
  (∀ kinds C, g_expr kinds C (code_body c) = true ->
     calls_P (FlambdaReaperFixFailsSpec.calls_of (code_body c))) ->
  repr_code_g F sol cannot_change code_deps unit_code_ids codes unboxed
    changed my_closures nr up cp id c
  = true ->
  calls_P (FlambdaReaperFixFailsSpec.calls_of (code_body c)).
Proof.
  intros IH H. destruct c as [params mc ret exn md body].
  cbn [repr_code_g code_body] in *.
  apply andb_true_iff in H as [H _].
  apply andb_true_iff in H as [_ Hch].
  destruct (code_change_u sol cannot_change code_deps unit_code_ids unboxed
              id md).
  - destruct (lookup id code_deps) as [cd | ];
      [ | rewrite andb_false_r in Hch; discriminate Hch ].
    cbv zeta in *.
    apply andb_true_iff in Hch as [_ Hch].
    apply andb_true_iff in Hch as [_ Hbody].
    exact (IH _ _ Hbody).
  - apply andb_true_iff in Hch as [_ Hbody].
    exact (IH _ _ Hbody).
Qed.

Lemma g_calls_P :
  (∀ e : expr, ∀ kinds C,
     g_expr kinds C e = true ->
     calls_P (FlambdaReaperFixFailsSpec.calls_of e))
  ∧ (∀ h : continuation_handler, ∀ kinds C ds,
       repr_handler_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up cp kinds C ds h
       = true ->
       calls_P (FlambdaReaperFixFailsSpec.handler_calls_of h)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH kinds C H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *.
    apply andb_true_iff in H as [_ Hb]. exact (IH _ _ Hb).
  - (* Let_static *)
    intros bindings body IHcode IH kinds C H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *.
    apply andb_true_iff in H as [Hbs Hb].
    intros ap Hin. apply in_app_or in Hin as [Hin | Hin];
      [ | exact (IH _ _ Hb ap Hin) ].
    apply in_flat_map in Hin as (b & Hbin & Hap).
    rewrite forallb_forall in Hbs. specialize (Hbs b Hbin).
    destruct b as [id c | id | s const];
      cbn [FlambdaReaperFixFailsSpec.binding_calls_of] in Hap;
      [ | destruct Hap | destruct Hap ].
    cbn [repr_binding_g] in Hbs.
    refine (code_calls_P id c (fun kinds C => IHcode id c Hbin kinds C) Hbs
              ap _).
    destruct c. exact Hap.
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH kinds C H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hh Hb].
    intros ap Hin. apply in_app_or in Hin as [Hin | Hin];
      [ exact (IHh _ _ _ Hh ap Hin) | exact (IH _ _ Hb ap Hin) ].
  - (* Let_cont_recursive *)
    intros handlers body IHh IH kinds C H.
    cbn [repr_expr_g FlambdaReaperFixFailsSpec.calls_of] in *. cbv zeta in *.
    apply andb_true_iff in H as [Hhs Hb].
    intros ap Hin. apply in_app_or in Hin as [Hin | Hin];
      [ | exact (IH _ _ Hb ap Hin) ].
    apply in_flat_map in Hin as ([k h] & Hkin & Hap).
    rewrite forallb_forall in Hhs.
    exact (IHh k h Hkin _ _ _ (Hhs _ Hkin) ap Hap).
  - (* Apply *)
    intros ap kinds C H. cbn [repr_expr_g] in H.
    intros ap' Hin. destruct Hin as [<- | []]. exact (cp_P _ _ H).
  - (* Apply_cont *)
    intros ac kinds C _ ap [].
  - (* Switch *)
    intros scrutinee arms kinds C _ ap [].
  - (* Invalid *)
    intros kinds C _ ap [].
  - (* Handler *)
    intros params md handler IH kinds C ds H.
    cbn [repr_handler_g FlambdaReaperFixFailsSpec.handler_calls_of] in *.
    apply andb_true_iff in H as [_ Hb]. exact (IH _ _ Hb).
Qed.

End Calls.

(* ======================================================================== *)
(* A call of unknown arity of [repr_call_u] avoids [up]                     *)
(* ======================================================================== *)

(* The link at one call. *)
Definition link_call (up : code_id -> bool) (cc : list node)
    (reach : bool -> variable -> code_id -> bool)
    (codes : finite_map code_metadata) (ap : apply_expr) : bool :=
  match ap_callee ap, ap_call_kind ap with
  | Var f, Indirect_unknown_arity =>
    forallb
      (fun '(id, _) =>
         negb (up id && reach false f id) || mem_node (Node_code_id id) cc)
      codes
  | _, _ => true
  end.

Lemma call_u_link (F : FlambdaReaperGraphSpec.facts) (sol : solution)
    (cannot_change : node -> bool) (code_deps : finite_map code_dep)
    (unit_code_ids : list code_id) (codes : finite_map code_metadata)
    (unboxed : list (node * unboxed_fields))
    (changed : list (node * closure_repr)) (my_closures : finite_map variable)
    (nr : code_id -> bool) (reach : bool -> variable -> code_id -> bool)
    (rem up : code_id -> bool) (cc : list node)
    (C : finite_map (list decision * bool)) (ap : apply_expr) :
  repr_call_u F sol cannot_change code_deps unit_code_ids codes unboxed
    changed my_closures nr reach rem up C ap
  = true ->
  link_call up cc reach codes ap = true.
Proof.
  intros H. unfold link_call.
  destruct (ap_callee ap) as [f | | ] eqn:Hcallee; try reflexivity.
  destruct (ap_call_kind ap) eqn:Hkind; try reflexivity.
  unfold repr_call_u, repr_call_p, up_call, up_wraps_call, keeps_wraps_call
    in H.
  rewrite Hcallee, Hkind in H. cbn [kind_calls] in H.
  destruct (code_id_actually_called F sol ap) as [i | ];
    [ destruct (up i) | ]; cbn [andb negb] in H;
    rewrite !orb_false_r in H;
    apply andb_true_iff in H as [_ Hav];
    unfold avoids_up in Hav; rewrite Hcallee in Hav;
    apply andb_true_iff in Hav as [_ Hall];
    rewrite forallb_forall in Hall |- *;
    intros [id md] Hin; specialize (Hall _ Hin); cbn beta iota in *;
    destruct (up id); cbn [andb negb orb] in *; try reflexivity;
    destruct (reach false f id); try reflexivity;
    rewrite orb_true_r in Hall; discriminate Hall.
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem repr_up_link : repr_up_link_statement.
Proof.
  intros nr up is_local F T cc code_deps dominated to_unbox tcr reach rem e H.
  unfold repr_up_unboxing_nr in H. cbv zeta in H.
  apply andb_true_iff in H as [H _].
  unfold upx_reach_in_table. apply forallb_forall. intros ap Hin.
  refine (proj1 (g_calls_P _ _ _ _ _ _ _ _ _ _ up _
                   (fun ap => link_call up cc reach (bound_code_metadata e) ap
                              = true)
                   _)
            e [] [] H ap Hin).
  intros C ap' Hc. exact (call_u_link _ _ _ _ _ _ _ _ _ _ _ _ _ cc C ap' Hc).
Qed.

Theorem repr_upx_link_iff_up : repr_upx_link_iff_up_statement.
Proof.
  intros nr up is_local F T cc code_deps dominated to_unbox tcr reach rem e
    Hx.
  split.
  - intros Hl.
    exact (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
           .repr_upx_link_within_up nr up is_local F T cc code_deps dominated
             to_unbox tcr reach rem e Hl Hx).
  - intros Hu.
    exact (repr_up_link nr up is_local F T cc code_deps dominated to_unbox
             tcr reach rem e Hu).
Qed.

Theorem repr_flow_upx_link_iff : repr_flow_upx_link_iff_statement.
Proof.
  intros nr up is_local F T cc code_deps dominated to_unbox tcr F1 T1 e Hx.
  exact (repr_upx_link_iff_up nr up is_local F T cc code_deps dominated
           to_unbox tcr (flow_reach2 F1 T1)
           (FlambdaReaperUnboxingRefinesReach3Spec.rem_reach F1 T1) e Hx).
Qed.

(* ======================================================================== *)
(* The calls of unknown arity and the table                                 *)
(* ======================================================================== *)

Section Extract.

Variable G : graph.
Variable noted : symbol -> Prop.
Variable deps : closure_dep -> Prop.
Variable cds : finite_map code_dep.
Variable keep : value_slot -> bool.
Variable codes : list (code_id * code).
Variable symbols : list symbol.
Variables slots_read heap_prims : Prop.
Variable used : code_id -> bool.

Local Abbreviation E ctx ce e :=
  (FlambdaReaperFlowProofs.expr_edges G noted deps cds keep codes symbols
     slots_read heap_prims ctx ce e).

(* The context of a call: outside code, or in code that [used] holds. *)
Definition live_ctx (ctx : option code_id) : Prop :=
  match ctx with
  | None => True
  | Some id => used id = true
  end.

(* The calls [l] have the edges of a call, in the context [ctx] or in a
   live one. *)
Definition edges_of (ctx : option code_id) (l : list apply_expr) : Prop :=
  ∀ ap, ap ∈ l ->
    ∃ (ctx' : option code_id) (ce' : finite_map (list node)),
      FlambdaReaperFlowProofs.apply_edges G noted codes ctx' ce' ap
      ∧ (ctx' = ctx ∨ live_ctx ctx').

Lemma live_calls_edges :
  (∀ e : expr, ∀ ctx ce, E ctx ce e -> edges_of ctx (live_calls used e))
  ∧ (∀ h : continuation_handler, ∀ ctx ce,
       FlambdaReaperFlowProofs.handler_edges G noted deps cds keep codes
         symbols slots_read heap_prims ctx ce h ->
       edges_of ctx (handler_live_calls used h)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH ctx ce H.
    cbn [FlambdaReaperFlowProofs.expr_edges live_calls] in *.
    exact (IH _ _ (proj2 H)).
  - (* Let_static *)
    intros bindings body IHcode IH ctx ce H.
    cbn [FlambdaReaperFlowProofs.expr_edges live_calls] in *.
    destruct H as [Hbs Hb].
    intros ap Hin. apply in_app_or in Hin as [Hin | Hin];
      [ | exact (IH _ _ Hb ap Hin) ].
    apply in_flat_map in Hin as (b & Hbin & Hap).
    pose proof (proj1 (FlambdaMapProofs.every_in _ _ _) Hbs b Hbin) as Hb'.
    destruct b as [id c | id | s const];
      cbn [binding_live_calls] in Hap; [ | destruct Hap | destruct Hap ].
    destruct c as [params mc ret exn md body'].
    destruct (used id) eqn:Hu; [ | destruct Hap ].
    cbn [FlambdaReaperFlowProofs.binding_edges
         FlambdaReaperFlowProofs.code_edges] in Hb'.
    destruct Hb' as
      [_ (cd & _ & _ & _ & _ & _ & _ & _ & _ & _ & _ & _ & Hbody)].
    destruct (IHcode id (Code params mc ret exn md body') Hbin _ _ Hbody ap
                Hap)
      as (ctx' & ce' & Hae & Hctx).
    exists ctx', ce'. split; [ exact Hae | right ].
    destruct Hctx as [-> | Hctx]; [ exact Hu | exact Hctx ].
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH ctx ce H.
    cbn [FlambdaReaperFlowProofs.expr_edges live_calls] in *.
    destruct H as [Hh Hb].
    intros ap Hin. apply in_app_or in Hin as [Hin | Hin];
      [ exact (IHh _ _ Hh ap Hin) | exact (IH _ _ Hb ap Hin) ].
  - (* Let_cont_recursive *)
    intros handlers body IHh IH ctx ce H.
    cbn [FlambdaReaperFlowProofs.expr_edges live_calls] in *.
    destruct H as [Hhs Hb].
    intros ap Hin. apply in_app_or in Hin as [Hin | Hin];
      [ | exact (IH _ _ Hb ap Hin) ].
    apply in_flat_map in Hin as ([k h] & Hkin & Hap).
    pose proof (proj1 (FlambdaMapProofs.every_in _ _ _) Hhs (k, h) Hkin)
      as Hh.
    cbn beta iota in Hh.
    exact (IHh k h Hkin _ _ Hh ap Hap).
  - (* Apply *)
    intros ap ctx ce H.
    cbn [FlambdaReaperFlowProofs.expr_edges live_calls] in *.
    intros ap' [<- | []]. exists ctx, ce.
    split; [ exact H | left; reflexivity ].
  - (* Apply_cont *)
    intros ac ctx ce _ ap [].
  - (* Switch *)
    intros scrutinee arms ctx ce _ ap [].
  - (* Invalid *)
    intros ctx ce _ ap [].
  - (* Handler *)
    intros params md handler IH ctx ce H.
    cbn [FlambdaReaperFlowProofs.handler_edges handler_live_calls] in *.
    exact (IH _ _ H).
Qed.

End Extract.

(* The rules at a call of unknown arity: the witness of the call is used
   (its code id is read into a node of any usage), so the node that reads
   the call witness of unknown arity of the callee [f], an alias of it
   where the call is live, and so the witness of unknown arity of each
   source of [f], to which the rules alias that node; the code that it
   names is then in the table. *)
Lemma unknown_call_chain (is_local : field -> bool) (G : graph)
    (S : solution) (ccw cc : node -> bool) (noted : symbol -> Prop)
    (codes : list (code_id * code)) (ctx : option code_id)
    (ce : finite_map (list node)) (ap : apply_expr) (f : variable)
    (a w_a : node) (id : code_id) :
  closed is_local G S ->
  FlambdaReaperCallingConventionsSpec.cc_closed G S ccw cc ->
  FlambdaReaperFlowProofs.apply_edges G noted codes ctx ce ap ->
  match ctx with
  | None => True
  | Some c => s_any_usage S (Node_code_id c) = true
  end ->
  ap_callee ap = Var f ->
  ap_call_kind ap = Indirect_unknown_arity ->
  s_sources S (Node_variable f) a = true ->
  s_any_source S (Node_variable f) = false ->
  g_constructor G a (Field_call_witness Unknown_arity_code_pointer) w_a ->
  g_constructor G w_a Field_code_id_of_call_witness (Node_code_id id) ->
  cc (Node_code_id id) = true.
Proof.
  intros Hcl Hcc Hae Hctx Hcallee Hkind Hsrc Hnany Hc1 Hc2.
  destruct Hae as (_ & _ & _ & returns & exn & _ & _ & Hcall).
  unfold FlambdaReaperFlowProofs.call_edges in Hcall. rewrite Hkind in Hcall.
  destruct Hcall
    as (ws & apply_node & called & Hlen & Hchain & Hany & Halias & Hacc).
  rewrite Hcallee in Hacc. cbn [node_of_simple] in Hacc.
  assert (Hgroups : ∃ g gs, FlambdaReaperFlowProofs.call_groups ap = g :: gs).
  { unfold FlambdaReaperFlowProofs.call_groups, at_least_one_group.
    destruct (group_by_parameter _ _) as [ | g gs]; eexists _, _;
      reflexivity. }
  destruct Hgroups as (g & gs & Hg). rewrite Hg in Hlen, Hchain.
  destruct ws as [ | w ws]; [ discriminate Hlen | ].
  cbn [combine FlambdaReaperFlowProofs.caller_chain_edges] in Hchain.
  destruct Hchain as (_ & _ & Hcalled & _).
  assert (Hw : s_has_usage S w = true).
  { apply (has_usage_accessor _ _ _ Hcl called Field_code_id_of_call_witness
             w); [ | exact Hcalled ].
    apply (has_usage_any _ _ _ Hcl). apply (any_usage_input _ _ _ Hcl).
    exact Hany. }
  assert (Hal : s_alias S w apply_node = true).
  { specialize (Halias w eq_refl).
    destruct ctx as [c | ];
      cbn [FlambdaReaperFlowProofs.cond_alias_edge] in Halias.
    - exact (alias_propagate _ _ _ Hcl _ _ _ Hctx Halias).
    - exact (alias_input _ _ _ Hcl _ _ Halias). }
  pose proof (has_usage_alias _ _ _ Hcl _ _ Hw Hal) as Hap.
  pose proof (alias_accessor_source _ _ _ Hcl _ _ _ _ _ Hacc Hsrc Hnany Hc1)
    as Hal2.
  pose proof (has_usage_alias _ _ _ Hcl _ _ Hap Hal2) as Hwa.
  exact (FlambdaReaperCallingConventionsSpec.cc_code_id_unknown_arity _ _ _ _
           Hcc _ _ _ Hc1 Hwa Hc2).
Qed.

Theorem unknown_source_in_table : unknown_source_in_table_statement.
Proof.
  intros flag is_local u e T cc ap f a id Hfrag Hclosed Hccc Hlive Hcallee
    Hkind Hsrc Hnany Halloc.
  destruct (FlambdaReaperFlowProofs.traverse_unit_facts flag u e True Hfrag
              (or_introl I))
    as (noted & deps & cds & Hedges & _).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local _ _
                Hclosed) as Hcl.
  destruct (FlambdaReaperCallingConventionsProofs.check_cc_closed_sound _ _ _
              Hccc) as [ccw Hcc].
  destruct (proj1 (live_calls_edges _ _ _ _ _ _ _ _ _
                     (fun c => mem_node (Node_code_id c) (t_any_usage T)))
              e None _ Hedges ap Hlive)
    as (ctx & ce & Hae & Hctx).
  assert (Hctx' :
            match ctx with
            | None => True
            | Some c =>
              s_any_usage (solution_of_tables T) (Node_code_id c) = true
            end).
  { destruct Hctx as [-> | Hctx]; [ exact I | ].
    destruct ctx; [ exact Hctx | exact I ]. }
  unfold alloc_unknown_code in Halloc.
  apply existsb_exists in Halloc as ([[b rel] w] & Hin1 & H1).
  apply andb_true_iff in H1 as [H1 Hex].
  apply andb_true_iff in H1 as [Hb Hrel].
  apply FlambdaReaperSolutionProofs.node_eqb_eq in Hb.
  apply FlambdaReaperSolutionProofs.field_eqb_eq in Hrel. subst b rel.
  apply existsb_exists in Hex as ([[w' rel'] c] & Hin2 & H2).
  apply andb_true_iff in H2 as [H2 Hc].
  apply andb_true_iff in H2 as [Hw Hrel'].
  apply FlambdaReaperSolutionProofs.node_eqb_eq in Hw, Hc.
  apply FlambdaReaperSolutionProofs.field_eqb_eq in Hrel'. subst w' rel' c.
  exact (unknown_call_chain is_local _ _ ccw (fun n => mem_node n cc) noted
           _ ctx ce ap f a w id Hcl Hcc Hae Hctx' Hcallee Hkind Hsrc Hnany
           Hin1 Hin2).
Qed.

(* The rules at a call of unknown arity whose callee [f] has any source:
   the node that reads the call witness of unknown arity of [f] has any
   source, and so the witness of the call, an alias of it where the call
   is live; the arguments of its first group then have any usage. *)
Lemma unknown_any_source_chain (is_local : field -> bool) (G : graph)
    (S : solution) (noted : symbol -> Prop) (codes : list (code_id * code))
    (ctx : option code_id) (ce : finite_map (list node)) (ap : apply_expr)
    (f : variable) (s : simple) :
  is_local_slots_only is_local ->
  closed is_local G S ->
  FlambdaReaperFlowProofs.apply_edges G noted codes ctx ce ap ->
  match ctx with
  | None => True
  | Some c => s_any_usage S (Node_code_id c) = true
  end ->
  ap_callee ap = Var f ->
  ap_call_kind ap = Indirect_unknown_arity ->
  s_any_source S (Node_variable f) = true ->
  s ∈ hd [] (FlambdaReaperFlowProofs.call_groups ap) ->
  s_any_usage S (node_of_simple s) = true.
Proof.
  intros Hslots Hcl Hae Hctx Hcallee Hkind Hfany Hs.
  destruct Hae as (_ & _ & _ & returns & exn & _ & _ & Hcall).
  unfold FlambdaReaperFlowProofs.call_edges in Hcall. rewrite Hkind in Hcall.
  destruct Hcall
    as (ws & apply_node & called & Hlen & Hchain & Hany & Halias & Hacc).
  rewrite Hcallee in Hacc. cbn [node_of_simple] in Hacc.
  assert (Hgroups : ∃ g gs, FlambdaReaperFlowProofs.call_groups ap = g :: gs).
  { unfold FlambdaReaperFlowProofs.call_groups, at_least_one_group.
    destruct (group_by_parameter _ _) as [ | g gs]; eexists _, _;
      reflexivity. }
  destruct Hgroups as (g & gs & Hg). rewrite Hg in Hlen, Hchain, Hs.
  cbn [hd] in Hs.
  destruct ws as [ | w ws]; [ discriminate Hlen | ].
  cbn [combine FlambdaReaperFlowProofs.caller_chain_edges] in Hchain.
  destruct Hchain as (Hargs & _).
  apply In_nth_error in Hs as [k Hk].
  assert (Hnl : is_local (Field_call_witness Unknown_arity_code_pointer)
                = false).
  { destruct (is_local _) eqn:Hl; [ | reflexivity ].
    destruct (Hslots _ Hl) as [[v Hv] | [fs Hfs]]; discriminate. }
  pose proof (any_source_accessor _ _ _ Hcl _ _ _ Hfany Hacc Hnl) as Hapa.
  assert (Hal : s_alias S w apply_node = true).
  { specialize (Halias w eq_refl).
    destruct ctx as [c | ];
      cbn [FlambdaReaperFlowProofs.cond_alias_edge] in Halias.
    - exact (alias_propagate _ _ _ Hcl _ _ _ Hctx Halias).
    - exact (alias_input _ _ _ Hcl _ _ Halias). }
  pose proof (any_source_alias _ _ _ Hcl _ _ Hal Hapa) as Hwa.
  exact (any_usage_argument _ _ _ Hcl _ _ _ Hwa (Hargs k s Hk)).
Qed.

Theorem unknown_any_source_escapes : unknown_any_source_escapes_statement.
Proof.
  intros flag is_local u e T ap f s Hslots Hfrag Hclosed Hlive Hcallee Hkind
    Hfany Hs.
  destruct (FlambdaReaperFlowProofs.traverse_unit_facts flag u e True Hfrag
              (or_introl I))
    as (noted & deps & cds & Hedges & _).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local _ _
                Hclosed) as Hcl.
  destruct (proj1 (live_calls_edges _ _ _ _ _ _ _ _ _
                     (fun c => mem_node (Node_code_id c) (t_any_usage T)))
              e None _ Hedges ap Hlive)
    as (ctx & ce & Hae & Hctx).
  assert (Hctx' :
            match ctx with
            | None => True
            | Some c =>
              s_any_usage (solution_of_tables T) (Node_code_id c) = true
            end).
  { destruct Hctx as [-> | Hctx]; [ exact I | ].
    destruct ctx; [ exact Hctx | exact I ]. }
  exact (unknown_any_source_chain is_local _ _ noted _ ctx ce ap f s Hslots
           Hcl Hae Hctx' Hcallee Hkind Hfany Hs).
Qed.

(* ======================================================================== *)
(* A call in code that no call enters                                       *)
(* ======================================================================== *)

Theorem link_dead_call_example : link_dead_call_example_statement.
Proof.
  unfold link_dead_call_example_statement. cbv zeta.
  split.
  { apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40).
    vm_compute. reflexivity. }
  split.
  { apply (FlambdaReaperLeastProofs.compute_least_sound _ _ 40).
    vm_compute. reflexivity. }
  do 2 (split; [ vm_compute; reflexivity | ]).
  split; [ vm_compute; left; reflexivity | ].
  repeat (split; [ vm_compute; reflexivity | ]).
  vm_compute. reflexivity.
Qed.

(* ======================================================================== *)
(* The link from an inclusion of the flows                                  *)
(* ======================================================================== *)

Theorem upx_link_within : upx_link_within_statement.
Proof.
  intros flag is_local u e T T1 cc up F1 Hfrag Hclosed Hccc Hwithin.
  unfold upx_link, upx_reach_in_table. apply forallb_forall.
  intros ap Hin.
  destruct (ap_callee ap) as [f | | ] eqn:Hcallee; try reflexivity.
  destruct (ap_call_kind ap) eqn:Hkind; try reflexivity.
  apply forallb_forall. intros [id md] Hmd. cbn beta iota.
  destruct (up id) eqn:Hup; [ | reflexivity ].
  destruct (flow_reach2 F1 T1 false f id) eqn:Hreach; [ | reflexivity ].
  destruct (Hwithin ap f id md Hin Hcallee Hkind Hmd Hup Hreach)
    as (Hlive & Hnany & a & Hsrc & Halloc).
  rewrite (unknown_source_in_table flag is_local u e T cc ap f a id Hfrag
             Hclosed Hccc Hlive Hcallee Hkind Hsrc Hnany Halloc).
  apply orb_true_r.
Qed.

(* The link of the statements with the inclusion: from the hypotheses. *)
Ltac link_of_within :=
  match goal with
  | Hw : unknown_flow_within ?up ?F1 ?T1 (traverse_unit ?flag ?u ?e) ?T ?e,
    Hf : in_flow_fragment ?e = true,
    Hc : check_closed ?is_local (traverse_unit ?flag ?u ?e) ?T = true,
    Hcc : check_cc_closed (traverse_unit ?flag ?u ?e) ?T ?cc = true |- _ =>
    pose proof (upx_link_within flag is_local u e T T1 cc up F1 Hf Hc Hcc Hw)
  end.

Theorem rebuild_repr_upx_within_refines_cc :
  rebuild_repr_upx_within_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up. intros.
  link_of_within.
  eapply (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
          .rebuild_repr_upx_link_refines_cc
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_within_observably :
  rebuild_repr_upx_within_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up. intros.
  link_of_within.
  eapply (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
          .rebuild_repr_upx_link_observably
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_within_local :
  rebuild_repr_upx_within_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up. intros.
  link_of_within.
  eapply (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
          .rebuild_repr_upx_link_local
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_within_with_types_refines_cc :
  rebuild_repr_upx_within_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up. intros.
  link_of_within.
  eapply (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
          .rebuild_repr_upx_link_with_types_refines_cc
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_within_with_types_local :
  rebuild_repr_upx_within_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up. intros.
  link_of_within.
  eapply (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
          .rebuild_repr_upx_link_with_types_local
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem rebuild_repr_upx_within_with_types_observably :
  rebuild_repr_upx_within_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up. intros.
  link_of_within.
  eapply (FlambdaReaperUnboxingRefinesClosuresUnknownProofs
          .rebuild_repr_upx_link_with_types_observably
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

(* ======================================================================== *)
(* The counterexample of round cf10                                         *)
(* ======================================================================== *)

Section ClosedExample.

Local Open Scope positive_scope.

Local Abbreviation e := UnknownClosedExample.unit_expr.
Local Abbreviation F := UnknownClosedExample.facts.
Local Abbreviation T := UnknownClosedExample.tables.
Local Abbreviation F1 := UnknownClosedExample.facts1.

(* The calls of the unit: the direct call of [x60], then the call of
   unknown arity of [x61]. *)
Definition closed_direct_call : apply_expr :=
  {| ap_callee := Var 60; ap_call_kind := Direct 54;
     ap_args := [Var 11]; ap_continuation := 20;
     ap_exn_continuation := 2; ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition closed_unknown_call : apply_expr :=
  {| ap_callee := Var 61; ap_call_kind := Indirect_unknown_arity;
     ap_args := [Var 11]; ap_continuation := 30;
     ap_exn_continuation := 2; ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Lemma closed_calls :
  FlambdaReaperFixFailsSpec.calls_of e
  = [closed_unknown_call; closed_direct_call].
Proof. vm_compute. reflexivity. Qed.

(* No source of [x61] in [T] has a call witness of unknown arity that
   names 54. *)
Lemma closed_no_source_54 :
  forallb
    (fun '(x, a) =>
       negb (node_eqb x (Node_variable 61) && alloc_unknown_code F a 54))
    (t_sources T)
  = true.
Proof. vm_compute. reflexivity. Qed.

Lemma closed_md_54 :
  (54, make_code_metadata [Singleton Value] [Singleton Value])
    ∈ bound_code_metadata e.
Proof. vm_compute. left. reflexivity. Qed.

Lemma closed_reach_54 :
  flow_reach2 F1 UnknownClosedExample.tables1 false 61 54 = true.
Proof. vm_compute. reflexivity. Qed.

Lemma closed_least_reach_54 :
  flow_reach2 F1 UnknownClosedExample.tables1_least false 61 54 = false.
Proof. vm_compute. reflexivity. Qed.

End ClosedExample.

Theorem unknown_flow_within_example :
  unknown_flow_within_example_statement.
Proof.
  split.
  - intros H.
    destruct (H closed_unknown_call 61%positive 54%positive _
                ltac:(rewrite closed_calls; left; reflexivity)
                eq_refl eq_refl closed_md_54 eq_refl closed_reach_54)
      as (_ & _ & a & Hsrc & Halloc).
    pose proof closed_no_source_54 as Hno.
    rewrite forallb_forall in Hno.
    apply FlambdaReaperSolutionProofs.mem_pair_In in Hsrc.
    specialize (Hno _ Hsrc). cbn beta iota in Hno.
    rewrite FlambdaReaperSolutionProofs.node_eqb_refl, Halloc in Hno.
    discriminate Hno.
  - intros ap f id md Hin Hcallee Hkind _ Hup Hreach.
    apply Pos.eqb_eq in Hup. subst id.
    rewrite closed_calls in Hin.
    destruct Hin as [<- | [<- | []]];
      cbn [ap_callee ap_call_kind closed_unknown_call closed_direct_call]
        in Hcallee, Hkind;
      [ | discriminate Hkind ].
    injection Hcallee as <-.
    rewrite closed_least_reach_54 in Hreach. discriminate Hreach.
Qed.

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

(* The relation of the two runs of the traversal over the first rebuild
   for code whose last parameters and last results the first rebuild
   deletes. Nothing here needs review.

   The induction of FlambdaReaperUnboxingRefinesWithin17CcSimProofs.v
   ([step_traverse_rt]) over the relation of
   FlambdaReaperUnboxingRefinesWithin17RetSimProofs.v ([env_relm]), with
   the check [ret_rebuild_expr] of
   FlambdaReaperUnboxingRefinesWithin17RetSpec.v: a call of code that
   changes its calling convention returns with no wrapper to a
   continuation that keeps exactly the results the code keeps
   ([make_apply_wrapper_cc_match]), its first parameters
   ([prefix_ok_of], from the parameters of a masked continuation being
   no more than its mask: [erm_long], kept as handlers are bound:
   [handler_mask_length_rt], [long_cons]), a step by
   FlambdaReaperUnboxingRefinesWithin17RetSimProofs.step_apply_le3. The
   body of code that changes its calling convention is rebuilt with its
   return continuation masked by the results kept
   ([rebuild_code_ret_body]); in the relation, the nodes of its results
   in the first rebuilt unit, renamed, are those of the unit that the
   mask keeps ([step_traverse_code_rt], with the code deps of as many
   results as kept and as all: [ret_lengths]). [ret_unit_facts] is
   FlambdaReaperUnboxingRefinesWithin17CcUnitProofs.cc_unit_facts over
   these. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec
  FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin15SimProofs
  FlambdaReaperUnboxingRefinesWithin16SimProofs
  FlambdaReaperUnboxingRefinesWithin17CcSimProofs
  FlambdaReaperUnboxingRefinesWithin17CcUnitProofs
  FlambdaReaperUnboxingRefinesWithin17RetSpec
  FlambdaReaperUnboxingRefinesWithin17RetSimProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs.
Import ListNotations.

Section InductionRet.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
(* The code ids of the unit, and those that it binds to code. *)
Variable ucids : list code_id.
Variable prepared : list code_id.
Variable ff : positive.
(* The table of the code that cannot change, the code deps of the unit and
   the metadata of its code, which the first rebuild reads. *)
Variable cc : node -> bool.
Variable cdeps : finite_map code_dep.
Variable codes : finite_map code_metadata.
(* The code deps of the two runs. *)
Variables cds1 cds : finite_map code_dep.
(* The facts of the run of the unit, at its end. *)
Variable Lfin : list fact.
(* Whether an argument may be given poison, and the calls of the terms. *)
Variable AP : node -> Prop.
Variable args_cond : apply_expr -> bool.

(* The reader of a node with a use through an accessor has one (the
   tables are closed). *)
Hypothesis Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
  s_has_usage sol x = true -> s_has_usage sol s = true.
(* A code id that the class allows a call or a closure to name is one
   that both runs prepare, or neither. *)
Hypothesis Hcode : ∀ id, apply_code_ok sol prepared id = true ->
  code_ok cds1 cds id.
(* The arguments of a call of code that keeps its calling convention,
   rebuilt. *)
Hypothesis Hargs : ∀ en ap,
  apply_calling_convention_change F sol cc cdeps ucids codes ap
  = Not_changing_calling_convention ->
  args_cond ap = true ->
  Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap).
(* A call whose callee changes its calling convention: its decisions of
   the results are as many as the results of the call, and the arguments
   it gives are the first arguments of the call. *)
Hypothesis Hchanged : ∀ en ap pds rds,
  apply_calling_convention_change F sol cc cdeps ucids codes ap
  = Changing_calling_convention pds rds ->
  args_cond ap = true ->
  length rds = length (unarize (ap_return_arity ap))
  ∧ Forall2 (arg_le AP) (changed_args sol en ap pds)
      (firstn (length (changed_args sol en ap pds)) (ap_args ap)).

Local Abbreviation rb := (rebuild_expr_cc F sol cc cdeps pdc ucids codes ff
  None).
Local Abbreviation rh := (rebuild_handler_cc F sol cc cdeps pdc ucids codes ff
  None).
Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

Lemma call_kind_kept_rel_rt (ck1 ck : call_kind) :
  call_kind_kept sol pres ucids prepared ck1 ck = true ->
  ck_rel cds1 cds pres ucids ck1 ck.
Proof.
  unfold call_kind_kept, ck_rel.
  destruct ck1 as [id1 | | o1], ck as [id | | o]; cbn; intros H;
    try discriminate; try exact I.
  - apply orb_true_iff in H as [H | H].
    + apply andb_true_iff in H as [H1 H2]. apply Pos.eqb_eq in H1.
      left. split; [ exact H1 | exact (Hcode _ H2) ].
    + right. destruct pres; try discriminate. split; [ reflexivity | exact H ].
  - destruct pres; try discriminate. split; [ reflexivity | exact H ].
Qed.

Lemma stepped_alone_rt (r : list (node * node)) (a1 a a' : acc) :
  sim r a1 a -> grows a a' -> stepped r a1 r a1 a'.
Proof.
  intros Hs Hg. apply stepped_same; [ | lia ].
  eapply sim_grow; [ exact Hs | exact Hg ].
Qed.

Lemma stepped_then_rt (r r' : list (node * node)) (a1 a1' a' : acc) :
  (∃ r', stepped r a1 r' a1' a') -> ∃ r', stepped r a1 r' a1' a'.
Proof. exact (fun H => H). Qed.

(* What the induction carries for a term [e]. *)
Definition step_expr_rt (e : expr) : Prop :=
  ∀ (en : rebuild_env) (env1 env : traverse_env) (r : list (node * node))
    (a1 a : acc),
    env_projections en = [] ->
    ret_rebuild_expr F sol pdc pres ucids prepared cc cdeps codes (rconts en) e
    = true ->
    sim r a1 a ->
    env_relm (free_continuations_of_expr (rb en e)) (rconts en) r (acc_next a1)
      env1 env ->
    env_should_preserve_direct_calls env = pres ->
    env_unit_code_ids env = ucids ->
    incl (acc_facts (traverse env e a)) Lfin ->
    calls_ok args_cond e = true ->
    ∃ r', stepped r a1 r' (traverse env1 (rb en e) a1) (traverse env e a).

Definition step_handler_rt (h : continuation_handler) : Prop :=
  ∀ (en : rebuild_env) (dead_check : bool) (mask : list bool)
    (env1 env : traverse_env) (r : list (node * node)) (a1 a : acc),
    env_projections en = [] ->
    ret_rebuild_handler F sol pdc pres ucids prepared cc cdeps codes
      (rconts en) h = true ->
    sim r a1 a ->
    env_relm (free_continuations_of_handler (rh en dead_check mask h))
      (rconts en) r (acc_next a1) env1 env ->
    env_should_preserve_direct_calls env = pres ->
    env_unit_code_ids env = ucids ->
    incl (acc_facts (traverse_handler env h a)) Lfin ->
    handler_calls_ok args_cond h = true ->
    ∃ r', stepped r a1 r'
            (traverse_handler env1 (rh en dead_check mask h) a1)
            (traverse_handler env h a).


Lemma named_cases_rt (kind : flambda_kind) (d : named) :
  plain_named kind d = true ->
  (∃ slot f id vs, d = Closure_of_set slot [(f, id)] vs
                   ∧ value_or_naked kind = true)
  ∨ ((∀ slot decls vs, d <> Closure_of_set slot decls vs)
     ∧ (∀ id vs, d <> Set_of_closures id vs)).
Proof.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn; intros H; try discriminate H;
    try (right; split; intros; discriminate).
  destruct decls as [ | [f id] [ | ? ?]]; try discriminate.
  left. exists slot, f, id, vs. split; [ reflexivity | exact H ].
Qed.

Lemma rebuild_let_other_rt (en : rebuild_env) (x : variable)
    (kind : flambda_kind) (d : named) (body : expr) :
  env_projections en = [] ->
  (∀ slot decls vs, d <> Closure_of_set slot decls vs) ->
  (∀ id vs, d <> Set_of_closures id vs) ->
  rb en (Let x kind d body)
  = if is_dead_var sol x kind then Invalid
    else if is_var_used sol x kind
    then Let x kind (rebuild_named sol en x d)
           (rb (bind_variables en [(x, kind)]) body)
    else rb (bind_variables en [(x, kind)]) body.
Proof.
  intros Hpr Hc Hs. cbn [rebuild_expr_cc].
  assert (Hnp : is_pending_projection en x d = false)
    by (unfold is_pending_projection; rewrite Hpr; destruct d; reflexivity).
  rewrite Hnp. destruct d; try reflexivity;
    [ exfalso; eapply Hs; reflexivity | exfalso; eapply Hc; reflexivity ].
Qed.

Lemma rebuild_let_closure_rt (en : rebuild_env) (x : variable)
    (kind : flambda_kind) (slot f : function_slot) (id : code_id)
    (vs : list (value_slot * simple)) (body : expr) :
  env_projections en = [] ->
  rb en (Let x kind (Closure_of_set slot [(f, id)] vs) body)
  = if is_dead_var sol x kind then Invalid
    else if is_var_used sol x kind
    then Let x kind
           (rebuild_set sol en (set_closure_nodes F (Node_variable x))
              (Closure_of_set slot [(f, id)] vs))
           (rb (bind_variables en [(x, kind)]) body)
    else rb (bind_variables en [(x, kind)]) body.
Proof.
  intros Hpr. cbn [rebuild_expr_cc].
  assert (Hnp : is_pending_projection en x
                  (Closure_of_set slot [(f, id)] vs) = false)
    by (unfold is_pending_projection; rewrite Hpr; reflexivity).
  rewrite Hnp, projections_one. cbn [existsb]. rewrite !orb_false_r.
  reflexivity.
Qed.

Lemma rebuild_apply_plain_rt (en : rebuild_env) (ap : apply_expr) :
  call_conts_kept (rconts en) ap = true ->
  rebuild_apply F sol pdc ucids ff None en ap = Invalid
  ∨ rebuild_apply F sol pdc ucids ff None en ap
    = Apply {| ap_callee := ap_callee ap;
               ap_call_kind := rewrite_call_kind F sol pdc ucids ap;
               ap_args := rebuild_arguments F sol en ap;
               ap_continuation := ap_continuation ap;
               ap_exn_continuation := ap_exn_continuation ap;
               ap_exn_extra_args := rebuild_exn_extra_args sol en ap;
               ap_args_arity := ap_args_arity ap;
               ap_return_arity := ap_return_arity ap |}.
Proof.
  intros H. unfold rebuild_apply.
  destruct (_ || _); [ left; reflexivity | right ].
  unfold make_apply_wrapper. cbn [ap_continuation].
  unfold call_conts_kept in H.
  destruct (lookup (ap_continuation ap) (rconts en)) as [mask | ];
    [ | reflexivity ].
  apply andb_true_iff in H as [H _]. rewrite H. reflexivity.
Qed.

(* A call of code that changes its calling convention, whose decisions
   keep every result, returning to a continuation that keeps them all,
   needs no wrapper. *)
Lemma forallb_combine_decisions (keeps : list bool)
    (rds : list param_decision) (kinds : list flambda_kind) :
  length rds = length kinds ->
  forallb (fun '(keep, (decision, _)) => Bool.eqb keep (is_kept decision))
    (combine keeps (combine rds kinds))
  = forallb (fun '(keep, decision) => Bool.eqb keep (is_kept decision))
      (combine keeps rds).
Proof.
  revert keeps kinds. induction rds as [ | dd rds IH];
    intros keeps kinds Hl; destruct kinds as [ | kd kinds];
    destruct keeps as [ | b keeps]; try discriminate Hl; try reflexivity.
  cbn [combine forallb]. rewrite IH by (cbn in Hl; lia). reflexivity.
Qed.

(* A call of code that changes its calling convention, returning to a
   continuation that keeps exactly the results that the code keeps, needs
   no wrapper. *)
Lemma make_apply_wrapper_cc_match (en : rebuild_env) (ap : apply_expr)
    (rds : list param_decision) (kinds : list flambda_kind) :
  length rds = length kinds ->
  forallb (fun '(keep, decision) => Bool.eqb keep (is_kept decision))
    (combine (masks_decisions (rconts en) (ap_continuation ap)
                (length rds))
       rds)
  = true ->
  make_apply_wrapper_cc ff en ap (combine rds kinds) = Apply ap.
Proof.
  intros Hl H. unfold make_apply_wrapper_cc, apply_decisions. cbv zeta.
  rewrite length_combine, <- Hl, Nat.min_id.
  rewrite forallb_combine_decisions by exact Hl.
  unfold masks_decisions in H. rewrite H. reflexivity.
Qed.

Lemma changing_known_arity_rt (ap : apply_expr)
    (pds rds : list param_decision) :
  apply_calling_convention_change F sol cc cdeps ucids codes ap
  = Changing_calling_convention pds rds ->
  rewrite_call_kind F sol pdc ucids ap <> Indirect_unknown_arity.
Proof.
  unfold apply_calling_convention_change, code_id_actually_called.
  intros H. destruct (ap_call_kind ap) eqn:Ek; [ | discriminate H | ];
    unfold rewrite_call_kind, called_call_kind; rewrite Ek;
    repeat match goal with
           | |- context [match ?x with _ => _ end] => destruct x
           end;
    try rewrite Ek; discriminate.
Qed.

Lemma value_used_rt (x : variable) (kind : flambda_kind) :
  value_or_naked kind = true -> is_var_used sol x kind = true ->
  s_has_usage sol (Node_variable x) = true.
Proof. destruct kind; cbn; auto; discriminate. Qed.

Lemma value_source_rt (x : variable) (kind : flambda_kind) :
  value_or_naked kind = true -> is_dead_var sol x kind = false ->
  s_has_source sol (Node_variable x) = true.
Proof.
  destruct kind; cbn; intros Hv H; try discriminate Hv;
    apply negb_false_iff in H; exact H.
Qed.

Lemma with_kinds_length_rt (params : list variable) :
  ∀ kinds : list flambda_kind, length (with_kinds params kinds) = length params.
Proof.
  induction params as [ | x params IH]; intros kinds; [ reflexivity | ].
  destruct kinds; cbn [with_kinds length]; f_equal; apply IH.
Qed.

Lemma handler_mask_length_rt (b : bool) (h : continuation_handler) :
  length (handler_mask sol b h) = length (handler_params h).
Proof.
  destruct h as [params md hb]. unfold handler_mask, params_to_keep.
  cbn [handler_params]. rewrite !length_map, with_kinds_length_rt. reflexivity.
Qed.

Lemma long_cons (masks : finite_map (list bool)) (env : traverse_env)
    (k : continuation) (mask : list bool) (ps : list node) :
  (∀ c m p, lookup c masks = Some m -> lookup c (tconts env) = Some p ->
     (length p <= length m)%nat) ->
  (length ps <= length mask)%nat ->
  ∀ c m p, lookup c ((k, mask) :: masks) = Some m ->
    lookup c (tconts (add_cont env k ps)) = Some p ->
    (length p <= length m)%nat.
Proof.
  intros H Hl c m p Lm Lp.
  change (tconts (add_cont env k ps)) with ((k, ps) :: tconts env) in Lp.
  rewrite lookup_cons in Lm. rewrite lookup_cons in Lp. destruct (Pos.eqb c k);
    [ injection Lm as <-; injection Lp as <-; exact Hl
    | exact (H c m p Lm Lp) ].
Qed.

Lemma step_fold_handlers_rt (env1 env : traverse_env)
    (masks : finite_map (list bool)) (K : list continuation)
    (G : continuation_handler -> continuation_handler)
    (handlers : list (continuation * continuation_handler)) :
  (∀ k h, (k, h) ∈ handlers -> plain_handler h = true) ->
  (∀ k h, (k, h) ∈ handlers -> ∀ r a1 a,
     sim r a1 a ->
     env_relm (free_continuations_of_handler (G h)) masks r (acc_next a1)
       env1 env ->
     incl (acc_facts (traverse_handler env h a)) Lfin ->
     ∃ r', stepped r a1 r' (traverse_handler env1 (G h) a1)
             (traverse_handler env h a)) ->
  ∀ r a1 a,
    sim r a1 a -> env_relm K masks r (acc_next a1) env1 env ->
    incl (flat_map (fun '(_, h) => free_continuations_of_handler h)
            (map (fun '(k, h) => (k, G h)) handlers)) K ->
    incl (acc_facts (List.fold_left (fun a '(_, h) => traverse_handler env h a)
                       handlers a)) Lfin ->
    ∃ r', stepped r a1 r'
            (List.fold_left (fun a '(_, h) => traverse_handler env1 h a)
               (map (fun '(k, h) => (k, G h)) handlers) a1)
            (List.fold_left (fun a '(_, h) => traverse_handler env h a)
               handlers a).
Proof.
  intros Hpl Hstep. induction handlers as [ | [k h] handlers IH];
    intros r a1 a Hs Henv HK Hinc.
  - exists r. apply stepped_refl. exact Hs.
  - cbn [map List.fold_left] in Hinc |- *. cbn [map flat_map] in HK.
    assert (Hrest : ∀ b, grows b (List.fold_left
                      (fun a '(_, h) => traverse_handler env h a) handlers b)).
    { intros b. apply grows_fold. intros a' [k' h'] Hin.
      apply (proj2 grows_traverse).
      exact (Hpl k' h' (or_intror Hin)). }
    destruct (Hstep k h (or_introl eq_refl) r a1 a Hs) as (r1 & S1).
    + eapply env_relm_incl; [ | exact Henv ].
      intros c Hc. apply HK. apply in_or_app. left. exact Hc.
    + eapply incl_tran; [ apply grows_facts, Hrest | exact Hinc ].
    + destruct (IH (fun k' h' H => Hpl k' h' (or_intror H))
                  (fun k' h' H => Hstep k' h' (or_intror H)) r1 _ _
                  (proj1 S1)) as (r2 & S2).
      * eapply env_relm_stepped; [ exact Henv | exact S1 ].
      * intros c Hc. apply HK. apply in_or_app. right. exact Hc.
      * exact Hinc.
      * exists r2. eapply stepped_trans; [ exact S1 | exact S2 ].
Qed.

Lemma step_traverse_rt :
  (∀ e, plain_expr e = true -> step_expr_rt e)
  ∧ (∀ h, plain_handler h = true -> step_handler_rt h).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> step_expr_rt e)
           (fun h => plain_handler h = true -> step_handler_rt h)).
  - (* Let *)
    intros x kind d body IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco.
    cbn [calls_ok] in Hco. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hn Hb].
    cbn [ret_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hd Hpl].
    cbn [traverse] in Hinc |- *.
    pose proof (proj1 grows_traverse body Hb env (traverse_named env x d a))
      as Gb.
    assert (Hinc0 : incl (acc_facts (traverse_named env x d a)) Lfin)
      by (eapply incl_tran; [ apply grows_facts; exact Gb | exact Hinc ]).
    destruct (named_cases_rt kind d Hn)
      as [(slot & f & id & vs & -> & Hvn) | (Hnc & Hns)].
    + rewrite (rebuild_let_closure_rt en x kind slot f id vs body Hpr)
        in Henv |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r.
        apply (stepped_alone_rt r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- cbn [traverse free_continuations_of_expr] in Henv |- *.
           cbn in Hd. rewrite (value_used_rt x kind Hvn Eused) in Hd.
           cbn in Hd. rewrite andb_true_r in Hd.
           pose proof (step_closure sol AP cds1 cds r a1 a env1 env en x slot
                         f id vs (set_closure_nodes F (Node_variable x)) Hs
                         (erm_slots _ _ _ _ _ _ Henv) (Hcode id Hd)
                         (value_source_rt x kind Hvn Edead)) as Hs1.
           pose proof (grows_next _ _ (grows_traverse_named env1 x
             (rebuild_set sol en (set_closure_nodes F (Node_variable x))
                (Closure_of_set slot [(f, id)] vs)) a1)) as Hk1.
           destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r _ _
                       eq_refl Hpl Hs1
                       (env_relm_ext _ _ _ _ _ _ _ _ (ext_refl r _) Hk1 Henv)
                       Hpres Hucids Hinc Hco) as (r' & S).
           exists r'. eapply stepped_trans; [ | exact S ].
           apply stepped_same; [ exact Hs1 | exact Hk1 ].
        -- destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r a1
                       (traverse_named env x _ a) eq_refl Hpl
                       (sim_grow _ _ _ _ _ _ _ _ Hs
                          (grows_traverse_named _ _ _ _))
                       Henv Hpres Hucids Hinc Hco) as (r' & S).
           exists r'. exact S.
    + rewrite (rebuild_let_other_rt en x kind d body Hpr Hnc Hns) in Henv |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r.
        apply (stepped_alone_rt r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- cbn [traverse free_continuations_of_expr] in Henv |- *.
           assert (Hbox : ∀ bn args, d = Prim (Unary (Box_number bn)) args ->
                     s_field_used sol (Node_variable x) (Field_boxed_number bn)
                     = true).
           { intros bn args ->. cbn in Hn, Hd.
             rewrite (value_used_rt x kind Hn Eused) in Hd. exact Hd. }
           pose proof (step_named sol AP cds1 cds r a1 a env1 env en x kind d Hs
                         (erm_code _ _ _ _ _ _ Henv) Hn Hnc Eused Hbox
                         (fun f s Hin Hu => Hacc _ _ _ (Hinc0 _ Hin) Hu)
                         Edead)
             as Hs1.
           pose proof (grows_next _ _ (grows_traverse_named env1 x
                                         (rebuild_named sol en x d) a1)) as Hk1.
           destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r _ _
                       eq_refl Hpl Hs1
                       (env_relm_ext _ _ _ _ _ _ _ _ (ext_refl r _) Hk1 Henv)
                       Hpres Hucids Hinc Hco) as (r' & S).
           exists r'. eapply stepped_trans; [ | exact S ].
           apply stepped_same; [ exact Hs1 | exact Hk1 ].
        -- destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r a1
                       (traverse_named env x d a) eq_refl Hpl
                       (sim_grow _ _ _ _ _ _ _ _ Hs
                          (grows_traverse_named _ _ _ _))
                       Henv Hpres Hucids Hinc Hco) as (r' & S).
           exists r'. exact S.
  - (* Let_static *)
    intros bindings body _ _ Hp. discriminate Hp.
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco.
    cbn [calls_ok] in Hco. apply andb_true_iff in Hco as [Hcoh Hco].
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [ret_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hph Hpb].
    cbn [traverse] in Hinc |- *.
    destruct h as [params md hb].
    set (mask := handler_mask sol
                   (handler_is_exn_handler (Handler params md hb))
                   (Handler params md hb)) in *.
    set (en_b := bind_continuations en [(k, mask)]).
    change (rb en (Let_cont_non_recursive k (Handler params md hb) body))
      with (if among k (free_continuations_of_expr (rb en_b body))
            then Let_cont_non_recursive k
                   (rh en true mask (Handler params md hb))
                   (rb en_b body)
            else rb en_b body) in Henv |- *.
    set (b := traverse_handler env (Handler params md hb) a) in *.
    set (c := exn_handler_deps env (Handler params md hb) b) in *.
    set (env_b := add_cont env k (handler_params (Handler params md hb))) in *.
    assert (Gh : grows a b) by (apply (proj2 grows_traverse); exact Hh).
    assert (Ge : grows b c) by apply grows_exn_handler.
    assert (Gb : grows c (traverse env_b body c))
      by (apply (proj1 grows_traverse); exact Hb).
    destruct (among k (free_continuations_of_expr (rb en_b body))) eqn:Ek.
    + cbn [traverse free_continuations_of_expr] in Henv |- *.
      destruct (IHh Hh en true mask env1 env r a1 a Hpr Hph Hs) as (r1 & S1).
      { eapply env_relm_incl; [ | exact Henv ].
        intros c0 Hc0. apply in_or_app. left. exact Hc0. }
      { exact Hpres. }
      { exact Hucids. }
      { eapply incl_tran; [ | exact Hinc ]. apply grows_facts.
        eapply grows_trans; [ exact Ge | exact Gb ]. }
      { exact Hcoh. }
      set (h1 := rh en true mask (Handler params md hb)) in *.
      set (b1 := traverse_handler env1 h1 a1) in *.
      destruct S1 as (Hs1 & He1 & Hk1).
      assert (Hs2 : sim r1 (exn_handler_deps env1 h1 b1) c).
      { exact (step_exn_handler sol AP cds1 cds r1 b1 b env1 env params md
                 (kept_handler_metadata None mask params md) _ hb Hs1
                 (erm_code _ _ _ _ _ _ Henv)
                 (kept_handler_metadata_exn mask params md)). }
      set (c1 := exn_handler_deps env1 h1 b1) in *.
      assert (Hk2 : (acc_next b1 <= acc_next c1)%positive)
        by apply grows_next, grows_exn_handler.
      pose proof (env_relm_ext _ _ _ _ _ _ _ _ He1
                    (Pos.le_trans _ _ _ Hk1 Hk2) Henv) as Henv1.
      assert (Henv_b : env_relm (free_continuations_of_expr (rb en_b body))
                         (rconts en_b) r1 (acc_next c1)
                         (add_cont env1 k (handler_params h1)) env_b).
      { constructor.
        - intros c0 Hc0. unfold en_b, env_b.
          cbn [bind_continuations add_cont FlambdaReaperRebuild.env_conts
               FlambdaReaperTraversal.env_conts app].
          rewrite !lookup_cons. destruct (Pos.eqb c0 k) eqn:E.
          + left. exists params. split; reflexivity.
          + apply (erm_conts _ _ _ _ _ _ Henv1 c0). apply in_or_app. right.
            apply in_without_other; [ exact Hc0 | ].
            intros ->. rewrite Pos.eqb_refl in E. discriminate.
        - exact (erm_code _ _ _ _ _ _ Henv1).
        - exact (erm_pres _ _ _ _ _ _ Henv1).
        - exact (erm_slots _ _ _ _ _ _ Henv1).
        - exact (erm_ucids _ _ _ _ _ _ Henv1).
        - apply long_cons; [ exact (erm_long _ _ _ _ _ _ Henv1) | ].
          unfold mask. rewrite handler_mask_length_rt. lia. }
      destruct (IH Hb en_b (add_cont env1 k (handler_params h1)) env_b r1 c1 c
                  eq_refl Hpb Hs2 Henv_b Hpres Hucids Hinc Hco)
        as (r3 & S3).
      exists r3. eapply stepped_trans; [ | exact S3 ].
      split; [ exact Hs2 | split; [ exact He1 | lia ] ].
    + assert (Hs' : sim r a1 c).
      { eapply sim_grow; [ exact Hs | eapply grows_trans; [ exact Gh
                                                          | exact Ge ] ]. }
      assert (Henv_b : env_relm (free_continuations_of_expr (rb en_b body))
                         (rconts en_b) r (acc_next a1) env1 env_b).
      { constructor; try exact (erm_code _ _ _ _ _ _ Henv);
          try exact (erm_pres _ _ _ _ _ _ Henv);
          try exact (erm_slots _ _ _ _ _ _ Henv);
          try exact (erm_ucids _ _ _ _ _ _ Henv);
          [ | apply long_cons; [ exact (erm_long _ _ _ _ _ _ Henv) | ];
              unfold mask; rewrite handler_mask_length_rt; lia ].
        intros c0 Hc0. unfold en_b, env_b.
        cbn [bind_continuations add_cont FlambdaReaperRebuild.env_conts
             FlambdaReaperTraversal.env_conts app].
        assert (E : Pos.eqb c0 k = false).
        { destruct (Pos.eqb c0 k) eqn:E; [ | reflexivity ].
          apply Pos.eqb_eq in E. subst c0. apply among_In in Hc0.
          rewrite Hc0 in Ek. discriminate. }
        rewrite !lookup_cons, E. exact (erm_conts _ _ _ _ _ _ Henv c0 Hc0). }
      exact (IH Hb en_b env1 env_b r a1 c eq_refl Hpb Hs' Henv_b Hpres Hucids
               Hinc Hco).
  - (* Let_cont_recursive *)
    intros handlers body IHh IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco.
    cbn [calls_ok] in Hco. apply andb_true_iff in Hco as [Hcohs Hco].
    rewrite forallb_forall in Hcohs.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [ret_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hphs Hpb].
    rewrite forallb_forall in Hhs, Hphs.
    set (ms := map (fun '(k, h) => (k, handler_mask sol false h)) handlers)
      in *.
    set (en' := bind_continuations en ms).
    set (G := fun h => rh en' false (handler_mask sol false h) h).
    change (rb en (Let_cont_recursive handlers body))
      with (Let_cont_recursive (map (fun '(k, h) => (k, G h)) handlers)
              (rb en' body)) in Henv |- *.
    cbn [traverse free_continuations_of_expr] in Henv, Hinc |- *.
    set (hs1 := map (fun '(k, h) => (k, G h)) handlers) in *.
    set (env1' := add_rec_conts env1 hs1) in *.
    set (env' := add_rec_conts env handlers) in *.
    destruct (add_rec_conts_fields env1 hs1) as (E1 & E2 & E3 & E4).
    destruct (add_rec_conts_fields env handlers) as (E1' & E2' & E3' & E4').
    assert (Hfst : map fst hs1 = map fst handlers).
    { unfold hs1. rewrite map_map. apply map_ext. intros [k h].
      reflexivity. }
    assert (Hin : env_relm
                    (flat_map (fun '(_, h) => free_continuations_of_handler h)
                       hs1 ++ free_continuations_of_expr (rb en' body))
                    (rconts en') r (acc_next a1) env1' env').
    { constructor.
      - intros c Hc. unfold env1', env'. rewrite !tconts_add_rec_conts.
        unfold en', ms. cbn [bind_continuations FlambdaReaperRebuild.env_conts].
        rewrite !lookup_app, !lookup_map_pairs. unfold hs1.
        rewrite lookup_map_pairs.
        destruct (lookup c handlers) as [h | ] eqn:Lc; cbn [option_map].
        + destruct h as [params md hb]. unfold conts_rel, ps_rel.
          left. exists params. split; reflexivity.
        + apply (erm_conts _ _ _ _ _ _ Henv). apply in_without_not;
            [ exact Hc | ].
          fold hs1. rewrite Hfst. exact (lookup_none_not_in c handlers Lc).
      - unfold env1', env'. rewrite E1, E1'. exact (erm_code _ _ _ _ _ _ Henv).
      - unfold env1', env'. rewrite E2, E2'. exact (erm_pres _ _ _ _ _ _ Henv).
      - unfold env1', env'. rewrite E3, E3'. exact (erm_slots _ _ _ _ _ _ Henv).
      - unfold env1', env'. rewrite E4, E4'.
        exact (erm_ucids _ _ _ _ _ _ Henv).
      - intros c m ps Lm Lp. unfold env' in Lp.
        rewrite tconts_add_rec_conts in Lp.
        unfold en', ms in Lm.
        cbn [bind_continuations FlambdaReaperRebuild.env_conts] in Lm.
        rewrite lookup_app, lookup_map_pairs in Lm.
        rewrite lookup_app, lookup_map_pairs in Lp.
        destruct (lookup c handlers) as [h | ]; cbn [option_map] in Lm, Lp.
        + injection Lm as <-. injection Lp as <-.
          rewrite handler_mask_length_rt. lia.
        + exact (erm_long _ _ _ _ _ _ Henv c m ps Lm Lp). }
    set (fold1 := List.fold_left (fun a '(_, h) => traverse_handler env1' h a)
                    hs1 a1).
    set (fold0 := List.fold_left (fun a '(_, h) => traverse_handler env' h a)
                    handlers a) in *.
    assert (Gb : grows fold0 (traverse env' body fold0))
      by (apply (proj1 grows_traverse); exact Hb).
    destruct (step_fold_handlers_rt env1' env' (rconts en')
                (flat_map (fun '(_, h) => free_continuations_of_handler h)
                   hs1 ++ free_continuations_of_expr (rb en' body)) G handlers
                (fun k h H => Hhs (k, h) H)) with (r := r) (a1 := a1) (a := a)
      as (r1 & S1).
    + intros k h H r0 b1 b Hs0 Henv0 Hinc0.
      apply (IHh k h H (Hhs (k, h) H) en' false (handler_mask sol false h)
               env1' env' r0 b1 b eq_refl (Hphs (k, h) H) Hs0 Henv0).
      * unfold env'. rewrite E2'. exact Hpres.
      * unfold env'. rewrite E4'. exact Hucids.
      * exact Hinc0.
      * exact (Hcohs (k, h) H).
    + exact Hs.
    + exact Hin.
    + intros c Hc. apply in_or_app. left. exact Hc.
    + eapply incl_tran; [ apply grows_facts; exact Gb | exact Hinc ].
    + destruct (IH Hb en' env1' env' r1 fold1 fold0 eq_refl Hpb (proj1 S1))
        as (r2 & S2).
      * eapply env_relm_incl;
          [ | eapply env_relm_stepped; [ exact Hin | exact S1 ] ].
        intros c Hc. apply in_or_app. right. exact Hc.
      * unfold env'. rewrite E2'. exact Hpres.
      * unfold env'. rewrite E4'. exact Hucids.
      * exact Hinc.
      * exact Hco.
      * exists r2. eapply stepped_trans; [ exact S1 | exact S2 ].
  - (* Apply *)
    intros ap _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc Hco.
    cbn [calls_ok] in Hco.
    cbn [ret_rebuild_expr] in Hpl. unfold ret_call_ok in Hpl.
    apply andb_true_iff in Hpl as [Hkept Hck].
    change (rb en (Apply ap))
      with (rebuild_apply_cc F sol cc cdeps pdc ucids codes ff None en ap)
      in Henv |- *.
    unfold rebuild_apply_cc in Henv |- *.
    destruct (apply_calling_convention_change F sol cc cdeps ucids codes ap)
      as [ | pds rds] eqn:Ech.
    + destruct (rebuild_apply_plain_rt en ap Hkept) as [E | E];
        rewrite E in Henv |- *; cbn [traverse] in Hinc |- *.
      * exists r. apply (stepped_alone_rt r a1 a);
          [ exact Hs | apply grows_traverse_apply ].
      * cbn [free_continuations_of_expr] in Henv.
        apply (step_apply2 sol AP cds1 cds _ (rconts en) en r a1 a env1 env ap
                 _ Hs Henv eq_refl);
          cbn [ap_callee ap_args_arity ap_continuation
               ap_exn_continuation ap_return_arity
               ap_exn_extra_args ap_args ap_call_kind];
          try reflexivity.
        -- left. reflexivity.
        -- right. left. reflexivity.
        -- exact Hkept.
        -- exact (Hargs en ap Ech Hco).
        -- rewrite Hpres, Hucids. apply call_kind_kept_rel_rt. exact Hck.
    + destruct (Hchanged en ap pds rds Ech Hco) as (Hlen & Hargs1).
      apply andb_true_iff in Hkept as [Hkept Hpre].
      apply andb_true_iff in Hkept as [Hke Hmatch].
      destruct (_ || _); cbn [traverse] in Hinc |- *.
      * exists r.
        apply (stepped_alone_rt r a1 a); [ exact Hs | ].
        apply grows_traverse_apply.
      * rewrite make_apply_wrapper_cc_match in Henv |- *
          by (cbn [ap_continuation]; assumption).
        cbn [traverse free_continuations_of_expr ap_continuation
             ap_exn_continuation] in Henv |- *.
        apply (step_apply_le3 sol AP cds1 cds _ (rconts en) en r a1 a env1 env
                 ap _ Hs Henv eq_refl);
          cbn [ap_callee ap_args_arity ap_continuation
               ap_exn_continuation ap_return_arity
               ap_exn_extra_args ap_args ap_call_kind];
          try reflexivity.
        -- left. reflexivity.
        -- right. left. reflexivity.
        -- exact Hke.
        -- apply prefix_ok_of; [ | exact Hpre ].
           intros mask ps Lm Lp.
           exact (erm_long _ _ _ _ _ _ Henv _ mask ps Lm Lp).
        -- exact (changing_known_arity_rt ap pds rds Ech).
        -- rewrite <- Hlen. unfold arity_of_decisions.
           cbn [unarize flat_map unarize_component].
           rewrite unarize_singletons, app_nil_r. apply kept_kinds_le.
        -- exact Hargs1.
        -- rewrite Hpres, Hucids. apply call_kind_kept_rel_rt. exact Hck.
  - (* Apply_cont *)
    intros ac _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc _.
    change (rb en (Apply_cont ac)) with (rebuild_apply_cont sol en ac)
      in Henv |- *.
    unfold rebuild_apply_cont in Henv |- *.
    destruct (rewrite_apply_cont sol en ac) as [ac1 | ] eqn:E;
      cbn [traverse free_continuations_of_expr] in Henv, Hinc |- *.
    + apply (step_apply_cont2 sol AP cds1 cds _ _ en r a1 a env1 env ac ac1 Hs
               Henv
               eq_refl); [ | exact E ].
      rewrite <- (rewrite_apply_cont_continuation sol en ac ac1 E).
      left. reflexivity.
    + exists r. apply (stepped_alone_rt r a1 a);
        [ exact Hs | apply grows_apply_cont_deps ].
  - (* Switch *)
    intros s arms _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc _.
    change (rb en (Switch s arms)) with (rebuild_switch sol en s arms)
      in Henv |- *.
    unfold rebuild_switch in Henv |- *.
    destruct (Keyed.is_empty _) eqn:E;
      cbn [traverse free_continuations_of_expr] in Henv, Hinc |- *.
    + exists r. apply (stepped_alone_rt r a1 a);
        [ exact Hs | apply grows_traverse_switch ].
    + apply (step_switch2 sol AP cds1 cds _ _ en r a1 a env1 env s arms Hs Henv
               eq_refl).
      intros d ac1 Hin. apply in_flat_map. exists (d, ac1).
      split; [ exact Hin | left; reflexivity ].
  - (* Invalid *)
    intros _ en env1 env r a1 a _ _ Hs _ _ _ _ _. cbn [traverse].
    exists r. apply stepped_refl. exact Hs.
  - (* Handler *)
    intros params md hb IH Hp en dc mask env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco.
    cbn [handler_calls_ok] in Hco.
    cbn [plain_handler] in Hp. cbn [ret_rebuild_handler] in Hpl.
    cbn [rebuild_handler_cc traverse_handler free_continuations_of_handler]
      in Henv, Hinc |- *.
    destruct (dc && existsb _ _).
    + exists r. apply (stepped_alone_rt r a1 a); [ exact Hs | ].
      exact (proj1 grows_traverse hb Hp env a).
    + exact (IH Hp (bind_variables en _) env1 env r a1 a eq_refl Hpl Hs Henv
               Hpres Hucids Hinc Hco).
Qed.

End InductionRet.

(* ======================================================================== *)
(* The code                                                                 *)
(* ======================================================================== *)

(* The mask of the return continuation of the body of code that the first
   rebuild changes: that of the results kept. *)
Definition ret_mask (change : calling_convention_change)
    : option (list bool) :=
  match change with
  | Not_changing_calling_convention => None
  | Changing_calling_convention _ rds => Some (map is_kept rds)
  end.

(* The results of the code deps of the two runs: as many where the code
   keeps its calling convention; those kept and all of them where it
   changes. *)
Definition ret_lengths (change : calling_convention_change)
    (cd1 cd : code_dep) : Prop :=
  match change with
  | Not_changing_calling_convention =>
    length (cd_return cd1) = length (cd_return cd)
  | Changing_calling_convention _ rds =>
    length (cd_return cd1) = length (kept_kinds rds)
    ∧ length (cd_return cd) = length rds
  end.

Lemma kept_kinds_kept_deleted (ks : list flambda_kind) (m : nat) :
  kept_kinds (map Keep ks ++ repeat Delete m) = ks.
Proof.
  rewrite kept_kinds_app, kept_kinds_keep,
    (kept_kinds_deleted (repeat Delete m)), app_nil_r; [ reflexivity | ].
  intros dd Hd. apply repeat_spec in Hd. exact Hd.
Qed.

Section BindingsRet.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
Variable ucids : list code_id.
Variable prepared : list code_id.
Variable ff : positive.
Variable cc : node -> bool.
Variable cdeps : finite_map code_dep.
Variable codes : finite_map code_metadata.
Variables cds1 cds : finite_map code_dep.
Variable Lfin : list fact.
Variable AP : node -> Prop.
Variable args_cond : apply_expr -> bool.

Hypothesis Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
  s_has_usage sol x = true -> s_has_usage sol s = true.
Hypothesis Hcode : ∀ id, apply_code_ok sol prepared id = true ->
  code_ok cds1 cds id.
Hypothesis Hargs : ∀ en ap,
  apply_calling_convention_change F sol cc cdeps ucids codes ap
  = Not_changing_calling_convention ->
  args_cond ap = true ->
  Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap).
Hypothesis Hchanged : ∀ en ap pds rds,
  apply_calling_convention_change F sol cc cdeps ucids codes ap
  = Changing_calling_convention pds rds ->
  args_cond ap = true ->
  length rds = length (unarize (ap_return_arity ap))
  ∧ Forall2 (arg_le AP) (changed_args sol en ap pds)
      (firstn (length (changed_args sol en ap pds)) (ap_args ap)).

Local Abbreviation rb := (rebuild_expr_cc F sol cc cdeps pdc ucids codes ff
  None).
Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

(* Code that keeps its calling convention, or whose decisions keep its
   first parameters and delete the others, and keep its first results and
   delete the others, with a return continuation other than its
   exception continuation. *)
Definition ret_code (id : code_id) (params : list variable)
    (ret exn : continuation) (md : code_metadata) : Prop :=
  ret <> exn
  ∧ (code_calling_convention_change sol cc cdeps ucids id md
     = Not_changing_calling_convention
     ∨ ∃ (ks : list flambda_kind) (m : nat) (ks' : list flambda_kind)
         (m' : nat),
         code_calling_convention_change sol cc cdeps ucids id md
         = Changing_calling_convention (map Keep ks ++ repeat Delete m)
             (map Keep ks' ++ repeat Delete m')
         ∧ (length params <= length ks + m)%nat).

Lemma rebuild_code_ret_body (id : code_id) (params : list variable)
    (mc : variable) (ret exn : continuation) (md : code_metadata)
    (body : expr) :
  ret_code id params ret exn md ->
  ∃ (k : nat) (md1 : code_metadata),
    rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id
      (Code params mc ret exn md body)
    = Code (firstn k params) mc ret exn md1
        (if existsb (fun '(x, kind) => is_dead_var sol x kind)
              ((mc, Value)
               :: with_kinds params (unarize (cm_params_arity md)))
         then Invalid
         else
           rb (bind_variables
                 (match
                    code_calling_convention_change sol cc cdeps ucids id md
                  with
                  | Not_changing_calling_convention => empty_env
                  | Changing_calling_convention _ rds =>
                    bind_continuations empty_env [(ret, map is_kept rds)]
                  end)
                 ((mc, Value)
                  :: with_kinds params (unarize (cm_params_arity md))))
             body).
Proof.
  intros (_ & [Hch | (ks & m & ks' & m' & Hch & Hl)]).
  - exists (length params). eexists. rewrite firstn_all.
    cbn [rebuild_code_cc]. rewrite Hch. reflexivity.
  - exists (length ks). eexists.
    cbn [rebuild_code_cc]. rewrite Hch. cbv zeta.
    rewrite kept_mask, filter_kept_prefix by exact Hl. reflexivity.
Qed.

Lemma step_traverse_code_rt (env1 env : traverse_env)
    (r : list (node * node)) (a1 a : acc) (id : code_id)
    (params : list variable) (mc : variable) (ret exn : continuation)
    (md : code_metadata) (body : expr) :
  ret_code id params ret exn md ->
  plain_expr body = true ->
  ret_rebuild_expr F sol pdc pres ucids prepared cc cdeps codes
    (match code_calling_convention_change sol cc cdeps ucids id md with
     | Not_changing_calling_convention => []
     | Changing_calling_convention _ rds => [(ret, map is_kept rds)]
     end)
    body
  = true ->
  sim r a1 a -> cds_le r (acc_next a1) cds1 cds ->
  (∀ cd1 cd, lookup id cds1 = Some cd1 -> lookup id cds = Some cd ->
     ret_lengths (code_calling_convention_change sol cc cdeps ucids id md)
       cd1 cd) ->
  lookup id cds1 <> None ->
  envs_ok pres ucids env1 env ->
  incl (acc_facts (traverse_code env id (Code params mc ret exn md body) a))
    Lfin ->
  calls_ok args_cond body = true ->
  ∃ r', stepped r a1 r'
          (traverse_code env1 id
             (rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id
                (Code params mc ret exn md body))
             a1)
          (traverse_code env id (Code params mc ret exn md body) a).
Proof.
  intros Hkr Hpl Hpr Hs Hcds Hret Hid (Ep & Ep' & Es & Eu & Eu') Hinc Hco.
  pose proof Hkr as (Hne & Hshape).
  destruct (rebuild_code_ret_body id params mc ret exn md body Hkr)
    as (k & md1 & ->).
  cbn [traverse_code] in Hinc |- *.
  rewrite (sim_cds1 _ _ _ _ _ _ _ Hs), (sim_cds _ _ _ _ _ _ _ Hs) in *.
  destruct (lookup id cds1) as [cd1 | ] eqn:L1; [ | contradiction ].
  destruct (Hcds id cd1 L1) as [(cd & L0 & Hle) Bcd].
  rewrite L0 in Hinc |- *.
  pose proof (Hret cd1 cd eq_refl L0) as Hlen.
  pose proof Hle as (_ & _ & Hr & Hx & _).
  set (b1 := add_facts _ a1). set (b := add_facts _ a) in Hinc |- *.
  assert (Hs1 : sim r b1 b)
    by exact (step_code_params_firstn sol AP cds1 cds r a1 a mc params k cd1
                cd Hs Hle Bcd).
  destruct (existsb _ _).
  - cbn [traverse]. exists r. apply stepped_same; [ | cbn; lia ].
    eapply sim_grow; [ exact Hs1 | ]. exact (proj1 grows_traverse body Hpl _ _).
  - set (en := bind_variables
                 (match
                    code_calling_convention_change sol cc cdeps ucids id md
                  with
                  | Not_changing_calling_convention => empty_env
                  | Changing_calling_convention _ rds =>
                    bind_continuations empty_env [(ret, map is_kept rds)]
                  end)
                 ((mc, Value)
                  :: with_kinds params (unarize (cm_params_arity md)))).
    assert (Hen : rconts en
                  = match
                      code_calling_convention_change sol cc cdeps ucids id md
                    with
                    | Not_changing_calling_convention => []
                    | Changing_calling_convention _ rds =>
                      [(ret, map is_kept rds)]
                    end)
      by (unfold en; destruct (code_calling_convention_change _ _ _ _ _ _);
          reflexivity).
    destruct (proj1 (step_traverse_rt F sol pdc pres ucids prepared ff cc
                       cdeps codes cds1 cds Lfin AP args_cond Hacc Hcode Hargs
                       Hchanged)
                body Hpl en (code_env env1 id ret exn cd1)
                (code_env env id ret exn cd) r b1 b
                ltac:(unfold en; destruct (code_calling_convention_change
                                              _ _ _ _ _ _); reflexivity)
                ltac:(rewrite Hen; exact Hpr) Hs1) as (r' & S).
    + constructor; cbn [code_env FlambdaReaperTraversal.env_conts
                        env_current_code_id env_should_preserve_direct_calls
                        env_value_slots_to_keep env_unit_code_ids].
      * intros c Hc. rewrite Hen. rewrite !lookup_cons.
        assert (Bret : all_below (acc_next b1) (cd_return cd1)).
        { intros n Hn. apply Bcd. unfold cd_nodes.
          apply in_or_app. right. right. apply in_or_app. left. exact Hn. }
        assert (Bexn : all_below (acc_next b1) [cd_exn cd1]).
        { intros n [<- | []]. apply Bcd. unfold cd_nodes.
          apply in_or_app. right. right. apply in_or_app. right. left.
          reflexivity. }
        destruct (Pos.eqb c exn) eqn:Ece.
        -- apply Pos.eqb_eq in Ece. subst c.
           assert (Hl0 : conts_rel2 r (acc_next b1) None (Some [cd_exn cd1])
                           (Some [cd_exn cd]))
             by (left; split; [ cbn; rewrite Hx; reflexivity | exact Bexn ]).
           destruct (code_calling_convention_change sol cc cdeps ucids id md);
             [ exact Hl0 | ].
           rewrite lookup_cons.
           destruct (Pos.eqb exn ret) eqn:E; [ | exact Hl0 ].
           apply Pos.eqb_eq in E. exfalso. exact (Hne (eq_sym E)).
        -- destruct (Pos.eqb c ret) eqn:Ecr.
           ++ apply Pos.eqb_eq in Ecr. subst c.
              destruct Hshape as [Hch | (ks & m & ks' & m' & Hch & _)];
                rewrite Hch in Hlen |- *.
              ** cbn [lookup]. left. split; [ | exact Bret ].
                 rewrite Hr, Hlen, firstn_all. reflexivity.
              ** rewrite lookup_cons, Pos.eqb_refl. right.
                 eexists. split; [ reflexivity | split; [ | exact Bret ] ].
                 destruct Hlen as [Hl1 Hl0].
                 rewrite kept_kinds_kept_deleted in Hl1.
                 rewrite length_app, length_map, repeat_length in Hl0.
                 rewrite Hr, Hl1, kept_mask.
                 rewrite filter_kept_prefix by lia. reflexivity.
           ++ destruct (code_calling_convention_change _ _ _ _ _ _);
                [ reflexivity | ].
              rewrite lookup_cons, Ecr. reflexivity.
      * reflexivity.
      * exact Ep.
      * exact Es.
      * exact Eu.
      * intros c m ps Lm Lp. rewrite Hen in Lm.
        destruct (code_calling_convention_change _ _ _ _ _ _) eqn:Hch;
          [ discriminate Lm | ].
        change (tconts (code_env env id ret exn cd))
          with [(exn, [cd_exn cd]); (ret, cd_return cd)] in Lp.
        rewrite lookup_cons in Lm.
        destruct (Pos.eqb c ret) eqn:Ecr; [ | discriminate Lm ].
        injection Lm as <-. apply Pos.eqb_eq in Ecr. subst c.
        rewrite lookup_cons in Lp.
        destruct (Pos.eqb ret exn) eqn:Ere.
        -- apply Pos.eqb_eq in Ere. exfalso. exact (Hne Ere).
        -- rewrite lookup_cons, Pos.eqb_refl in Lp. injection Lp as <-.
           destruct Hlen as [_ Hl0]. rewrite Hl0, length_map. lia.
    + exact Ep'.
    + exact Eu'.
    + exact Hinc.
    + exact Hco.
    + exists r'. exact S.
Qed.

Lemma step_traverse_bindings_rt (env1 env : traverse_env)
    (bs : list static_binding) :
  ∀ (r : list (node * node)) (a1 a : acc),
    sim r a1 a -> cds_le r (acc_next a1) cds1 cds ->
    forallb plain_binding bs = true ->
    (∀ id params mc ret exn md body,
       Bind_code id (Code params mc ret exn md body) ∈ bs ->
       ret_rebuild_expr F sol pdc pres ucids prepared cc cdeps codes
         (match code_calling_convention_change sol cc cdeps ucids id md with
          | Not_changing_calling_convention => []
          | Changing_calling_convention _ rds => [(ret, map is_kept rds)]
          end)
         body
       = true) ->
    (∀ id params mc ret exn md body,
       Bind_code id (Code params mc ret exn md body) ∈ bs ->
       ret_code id params ret exn md
       ∧ ∀ cd1 cd, lookup id cds1 = Some cd1 -> lookup id cds = Some cd ->
           ret_lengths (code_calling_convention_change sol cc cdeps ucids id md)
             cd1 cd) ->
    (∀ id c, Bind_code id c ∈ bs -> is_code_id_used sol id = true ->
       lookup id cds1 <> None) ->
    (∀ id c, Bind_code id c ∈ bs -> calls_ok args_cond (code_body c) = true) ->
    envs_ok pres ucids env1 env ->
    incl (acc_facts (List.fold_left (fun a b => traverse_binding env b a)
                       bs a)) Lfin ->
    ∃ r', stepped r a1 r'
            (List.fold_left (fun a b => traverse_binding env1 b a)
               (map (rbind_cc F sol cc cdeps pdc ucids codes ff) bs) a1)
            (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  induction bs as [ | b bs IH];
    intros r a1 a Hs Hcds Hpl Hpr Hkr Hused Hcob Henv Hinc.
  - exists r. apply stepped_refl. exact Hs.
  - cbn [forallb] in Hpl. apply andb_true_iff in Hpl as [Hb Hpl].
    cbn [map List.fold_left] in Hinc |- *.
    assert (Hrest : ∀ x, grows x (List.fold_left
                       (fun a b => traverse_binding env b a) bs x)).
    { intros x. apply grows_fold. intros a' b' Hb'.
      rewrite forallb_forall in Hpl. specialize (Hpl b' Hb').
      destruct b' as [id' c' | id' | s' const']; cbn in Hpl |- *;
        try apply grows_refl; try discriminate Hpl.
      exact (grows_traverse_code env id' c' a' Hpl). }
    assert (Hpr' : ∀ id params mc ret exn md body,
              Bind_code id (Code params mc ret exn md body) ∈ bs ->
              ret_rebuild_expr F sol pdc pres ucids prepared cc cdeps codes
                (match code_calling_convention_change sol cc cdeps ucids id md
                 with
                 | Not_changing_calling_convention => []
                 | Changing_calling_convention _ rds =>
                   [(ret, map is_kept rds)]
                 end)
                body
              = true)
      by (intros id params mc ret exn md body H;
          apply (Hpr id params mc ret exn md body); right; exact H).
    assert (Hkr' : ∀ id params mc ret exn md body,
              Bind_code id (Code params mc ret exn md body) ∈ bs ->
              ret_code id params ret exn md
              ∧ ∀ cd1 cd, lookup id cds1 = Some cd1 ->
                  lookup id cds = Some cd ->
                  ret_lengths
                    (code_calling_convention_change sol cc cdeps ucids id md)
                    cd1 cd)
      by (intros id params mc ret exn md body H;
          apply (Hkr id params mc ret exn md body); right; exact H).
    assert (Hused' : ∀ id c, Bind_code id c ∈ bs ->
              is_code_id_used sol id = true -> lookup id cds1 <> None)
      by (intros id c H; apply (Hused id c); right; exact H).
    assert (Hcob' : ∀ id c, Bind_code id c ∈ bs ->
              calls_ok args_cond (code_body c) = true)
      by (intros id c H; apply (Hcob id c); right; exact H).
    destruct b as [id c | id | s const]; cbn in Hb; try discriminate Hb.
    + cbn [rbind_cc]. destruct (is_code_id_used sol id) eqn:Eu.
      * cbn [traverse_binding] in Hinc |- *.
        destruct c as [params mc ret exn md body].
        destruct (Hkr id params mc ret exn md body (or_introl eq_refl))
          as [Hk0 Hr0].
        destruct (step_traverse_code_rt env1 env r a1 a id params mc ret exn
                    md body Hk0 Hb
                    (Hpr id params mc ret exn md body (or_introl eq_refl)) Hs
                    Hcds Hr0
                    (Hused _ _ (or_introl eq_refl) Eu) Henv)
          as (r1 & (Hs1 & He1 & Hk1)).
        { eapply incl_tran; [ apply grows_facts, Hrest | exact Hinc ]. }
        { exact (Hcob _ _ (or_introl eq_refl)). }
        destruct (IH r1 _ _ Hs1 (cds_le_ext _ _ _ _ _ _ He1 Hk1 Hcds)
                    Hpl Hpr' Hkr' Hused' Hcob' Henv Hinc) as (r2 & S2).
        exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
      * cbn [traverse_binding] in Hinc |- *.
        exact (IH r a1 _ (sim_grow _ _ _ _ _ _ _ _ Hs
                            (grows_traverse_code env id c a Hb))
                 Hcds Hpl Hpr' Hkr' Hused' Hcob' Henv Hinc).
    + cbn [rbind_cc traverse_binding] in Hinc |- *.
      exact (IH r a1 a Hs Hcds Hpl Hpr' Hkr' Hused' Hcob' Henv Hinc).
Qed.


End BindingsRet.
(* The traversal of the term after the code, and the end of the unit. *)
Lemma step_body_end_rt (F : facts) (sol : solution) (pdc : bool)
    (pres : should_preserve_direct_calls) (ucids prepared : list code_id)
    (ff : positive) (cc : node -> bool) (cdeps : finite_map code_dep)
    (codes : finite_map code_metadata) (cds1 cds : finite_map code_dep)
    (Lfin : list fact)
    (AP : node -> Prop) (args_cond : apply_expr -> bool)
    (Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
              s_has_usage sol x = true -> s_has_usage sol s = true)
    (Hcode : ∀ id, apply_code_ok sol prepared id = true ->
               code_ok cds1 cds id)
    (Hargs : ∀ en ap,
       apply_calling_convention_change F sol cc cdeps ucids codes ap
       = Not_changing_calling_convention ->
       args_cond ap = true ->
       Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap))
    (Hchanged : ∀ en ap pds rds,
       apply_calling_convention_change F sol cc cdeps ucids codes ap
       = Changing_calling_convention pds rds ->
       args_cond ap = true ->
       length rds = length (unarize (ap_return_arity ap))
       ∧ Forall2 (arg_le AP) (changed_args sol en ap pds)
           (firstn (length (changed_args sol en ap pds)) (ap_args ap)))
    (env1 env : traverse_env) (body : expr) (en : rebuild_env)
    (r : list (node * node)) (b1 b : acc) (syms : list symbol)
    (ke kr : continuation) :
  plain_expr body = true -> env_projections en = [] -> rconts en = [] ->
  ret_rebuild_expr F sol pdc pres ucids prepared cc cdeps codes [] body
  = true ->
  calls_ok args_cond body = true ->
  sim sol AP cds1 cds r b1 b -> cds_le r (acc_next b1) cds1 cds ->
  ext [] r 3 -> (3 <= acc_next b1)%positive ->
  tconts env1 = [(ke, [Node_made 2]); (kr, [Node_made 1])] ->
  tconts env = [(ke, [Node_made 2]); (kr, [Node_made 1])] ->
  env_current_code_id env1 = env_current_code_id env ->
  envs_ok pres ucids env1 env ->
  Lfin = acc_facts (unit_end syms (traverse env body b)) ->
  ∃ r', sim sol AP cds1 cds r'
          (unit_end syms
             (traverse env1
                (rebuild_expr_cc F sol cc cdeps pdc ucids codes ff None en
                   body) b1))
          (unit_end syms (traverse env body b)).
Proof.
  intros Hb Hpr Hen Hplr Hco Hs Hcds He Hk E1 E0 Ec Henvs ->.
  destruct Henvs as (Ep & Ep' & Es & Eu & Eu').
  destruct (proj1 (step_traverse_rt F sol pdc pres ucids prepared ff cc
                     cdeps codes cds1 cds _ AP args_cond Hacc Hcode Hargs
                     Hchanged) body Hb en env1 env r b1 b
                Hpr) as (r1 & S1).
  - rewrite Hen. exact Hplr.
  - exact Hs.
  - constructor; [ | exact Ec | exact Ep | exact Es | exact Eu
                  | intros c m p Lm; rewrite Hen in Lm; discriminate Lm ].
    intros c _. rewrite Hen, E1, E0. cbn [lookup].
    destruct (Pos.eqb c ke); [ | destruct (Pos.eqb c kr) ];
      [ | | reflexivity ];
      (left; split; [ cbn; rewrite renamed_start by (exact He || (cbn; lia));
                      reflexivity
                    | intros n [<- | []]; cbn; lia ]).
  - exact Ep'.
  - exact Eu'.
  - apply grows_facts, grows_unit_end.
  - exact Hco.
  - destruct S1 as (Hs1 & He1 & Hk1).
    assert (He' : ext [] r1 3) by exact (ext_trans _ _ _ _ _ Hk He He1).
    assert (Hs2 : sim sol AP cds1 cds r1
                    (add_fact (Fact_any_usage (Node_made 1))
                       (traverse env1 (rebuild_expr_cc F sol cc cdeps pdc ucids
                                         codes ff None en body) b1))
                    (add_fact (Fact_any_usage (Node_made 1))
                       (traverse env body b))).
    { apply sim_add_in; [ exact Hs1 | ]. intros g [<- | []].
      split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_start by (exact He' || (cbn; lia));
               reflexivity | ].
      intros n [<- | []]. cbn. lia. }
    destruct (step_resolve_le sol AP cds1 cds r1 _ _ syms Hs2)
      as (r2 & (Hs3 & _)).
    + exact (cds_le_ext _ _ _ _ _ _ He1 Hk1 Hcds).
    + exists r2. exact Hs3.
Qed.
(* ======================================================================== *)
(* The unit                                                                 *)
(* ======================================================================== *)

(* The facts of the unit and those of its first rebuild, related by a
   renaming, where the code of the unit keeps its calling convention or
   has its last parameters deleted and its results kept, and the calls of
   code that changes give the first arguments. *)
Theorem ret_unit_facts (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) (AP : node -> Prop)
    (args_cond : apply_expr -> bool) :
  (∀ en ap,
     apply_calling_convention_change (traverse_unit flag u e)
       (solution_of_tables T) (fun n => mem_node n cannot_change)
       (unit_code_deps flag u e) (static_names code_ids_bound e)
       (bound_code_metadata e) ap
     = Not_changing_calling_convention ->
     args_cond ap = true ->
     Forall2 (arg_le AP)
       (rebuild_arguments (traverse_unit flag u e) (solution_of_tables T) en
          ap)
       (ap_args ap)) ->
  (∀ en ap pds rds,
     apply_calling_convention_change (traverse_unit flag u e)
       (solution_of_tables T) (fun n => mem_node n cannot_change)
       (unit_code_deps flag u e) (static_names code_ids_bound e)
       (bound_code_metadata e) ap
     = Changing_calling_convention pds rds ->
     args_cond ap = true ->
     length rds = length (unarize (ap_return_arity ap))
     ∧ Forall2 (arg_le AP) (changed_args (solution_of_tables T) en ap pds)
         (firstn (length (changed_args (solution_of_tables T) en ap pds))
            (ap_args ap))) ->
  unit_calls_ok args_cond e = true ->
  plain_unit e = true ->
  (∀ id params mc ret exn md body,
     Bind_code id (Code params mc ret exn md body) ∈ unit_bindings e ->
     cm_is_tupled md = false
     ∧ ret_code (solution_of_tables T) (static_names code_ids_bound e)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e) id
         params ret exn md
     ∧ match
         code_calling_convention_change (solution_of_tables T)
           (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
           (static_names code_ids_bound e) id md
       with
       | Not_changing_calling_convention => True
       | Changing_calling_convention _ rds =>
         length rds = length (unarize (cm_result_arity md))
       end) ->
  ret_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) (fun n => mem_node n cannot_change)
    (unit_code_deps flag u e) e
  = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  ∃ (r : list (node * node)) (L1 L : list fact),
    traverse_unit flag u e = facts_of_list L
    ∧ traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)
      = facts_of_list L1
    ∧ keys_made r
    ∧ (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) AP (rename_fact r g) L).
Proof.
  intros Hargs Hch Hco Hpu Hkr Hpr Hcl.
  unfold first_rebuild, rebuild_unit_cc_from_tables, rebuild_unit_cc.
  set (F := traverse_unit flag u e) in *.
  set (sol := solution_of_tables T) in *.
  set (cc := fun n => mem_node n cannot_change) in *.
  set (cdeps := unit_code_deps flag u e) in *.
  set (ucids := static_names code_ids_bound e) in *.
  set (codes := bound_code_metadata e) in *.
  set (ff := fresh_name (names_of e)).
  set (pres := should_preserve_of_flag flag) in *.
  set (prepared := unit_code_ids_prepared e).
  set (e1 := rebuild_expr_cc F sol cc cdeps pdc ucids codes ff None empty_env
               e).
  set (syms := static_names symbols_of_binding e).
  set (A := unit_end syms (traverse (unit_env flag u e) e start_acc)).
  assert (HF : F = facts_of_list (acc_facts A))
    by exact (traverse_unit_eq flag u e).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound is_local F T Hcl)
    as HS.
  pose proof (closed_accessor is_local T F (acc_facts A) HF HS) as Hacc.
  assert (Core : ∃ r X1 X,
             sim sol AP X1 X r
               (unit_end syms (traverse (unit_env flag u e1) e1 start_acc)) A
             ∧ static_names symbols_of_binding e1 = syms).
  { destruct (plain_unit_cases e Hpu)
      as [(bs & body & Ee & Hpb & Hd & Hb) | Hplain].
    - subst e. cbn [unit_calls_ok] in Hco.
      apply andb_true_iff in Hco as [Hcobs Hcob].
      rewrite forallb_forall in Hcobs.
      assert (Hcob' : ∀ id c, Bind_code id c ∈ bs ->
                calls_ok args_cond (code_body c) = true)
        by (intros id c Hc; exact (Hcobs _ Hc)).
      assert (Hstb : ∀ f, static_names f body = [])
        by (intros f; exact (proj1 (static_names_plain f) body Hb)).
      cbn [unit_bindings] in Hkr.

      assert (Hle : Forall (le_binding sol cc cdeps ucids) bs).
      { apply Forall_forall. intros b Hb0. rewrite forallb_forall in Hpb.
        specialize (Hpb b Hb0).
        destruct b as [id c | id | s const]; cbn in Hpb |- *;
          [ | exact I | discriminate Hpb ].
        destruct c as [params mc ret exn md cbody].
        destruct (Hkr id params mc ret exn md cbody Hb0)
          as (Ht & (_ & [Hc | (ks & m & ks' & m' & Hc & _)]) & _).
        - split; [ exact Ht | left; exact Hc ].
        - split; [ exact Ht | right; exists ks, m; eexists; exact Hc ]. }
      set (bs1 := map (rbind_cc F sol cc cdeps pdc ucids codes ff) bs).
      set (body1 := rebuild_expr_cc F sol cc cdeps pdc ucids codes ff None
                      (bind_variables empty_env []) body).
      assert (Ee1 : e1 = Let_static bs1 body1).
      { unfold e1, bs1.
        rewrite <- (rebuild_bindings_cc_le F sol cc cdeps pdc ucids codes ff
                      empty_env bs Hle).
        reflexivity. }
      destruct (proj1 (rebuilt_plain_cc F sol pdc ucids ff cc cdeps codes)
                  body Hb (bind_variables empty_env []) eq_refl) as [P1 P2].
      assert (Hstb1 : ∀ f, static_names f body1 = [])
        by (intros f; exact (proj1 (static_names_plain f) body1 P1)).
      unfold A. rewrite Ee1.
      set (env1 := unit_env flag u (Let_static bs1 body1)).
      set (env := unit_env flag u (Let_static bs body)).
      cbn [traverse].
      rewrite (static_fold_id env1 bs1
                 (rbind_cc_no_symbol F sol cc cdeps pdc ucids codes ff bs
                    Hpb)).
      rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)).
      set (P1' := List.fold_left (fun a b => prepare_binding b a) bs1
                    start_acc).
      set (P0 := List.fold_left (fun a b => prepare_binding b a) bs start_acc).
      assert (Hnd : NoDup (flat_map code_ids_bound bs))
        by (apply distinct_NoDup; exact Hd).
      destruct (step_prepare_bindings_le F sol cc cdeps pdc ucids codes ff AP
                  bs [] start_acc start_acc (sim_start sol AP) eq_refl
                  eq_refl)
        as (r1 & S1 & HaP & HcP & Hcds1).
      { intros id cd1 L. discriminate L. }
      { intros id _. reflexivity. }
      { exact Hle. }
      { exact Hnd. }
      { intros id _. reflexivity. }
      fold bs1 P1' P0 in S1, HaP, HcP, Hcds1.
      set (cds1 := acc_code_deps P1') in *.
      set (cds := acc_code_deps P0) in *.
      assert (Hprep : ∀ id, among id prepared = true <->
                             ∃ c, Bind_code id c ∈ bs).
      { intros id. unfold prepared, unit_code_ids_prepared.
        cbn [FlambdaReaperFlowSpec.unit_codes].
        rewrite (proj1 unit_codes_plain body Hb), app_nil_r.
        rewrite among_In, in_map_iff. split.
        - intros ([id' c] & Eid & Hin). cbn [fst] in Eid. subst id'.
          apply in_flat_map in Hin as (b & Hb' & Hin).
          destruct b as [i0 c0 | i0 | s0 k0]; cbn in Hin; try contradiction.
          destruct Hin as [Heq | []]. injection Heq as -> ->.
          exists c. exact Hb'.
        - intros (c & Hc). exists (id, c). split; [ reflexivity | ].
          apply in_flat_map. exists (Bind_code id c).
          split; [ exact Hc | left; reflexivity ]. }
      assert (Hcode : ∀ id, apply_code_ok sol prepared id = true ->
                            code_ok cds1 cds id).
      { intros id Hok L1. unfold cds1, P1' in L1.
        apply prepare_fold_lookup_none in L1 as [Hn1 _].
        unfold cds, P0. rewrite prepare_fold_lookup_other; [ reflexivity | ].
        intros c Hc.
        assert (Hu : s_has_usage sol (Node_code_id id) = true).
        { unfold apply_code_ok in Hok.
          destruct (among id prepared) eqn:Ea; [ exact Hok | ].
          exfalso. assert (Ht : among id prepared = true)
            by (apply Hprep; exists c; exact Hc).
          congruence. }
        apply (Hn1 (rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id
                      c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind_cc]. unfold is_code_id_used.
        rewrite Hu. reflexivity. }
      unfold ret_rebuild in Hpr. cbv beta zeta iota in Hpr.
      apply andb_true_iff in Hpr as [Hprs Hprb0].
      assert (Hprb : ∀ id params mc ret exn md body,
                Bind_code id (Code params mc ret exn md body) ∈ bs ->
                ret_rebuild_expr F sol pdc pres ucids prepared cc cdeps codes
                  (match code_calling_convention_change sol cc cdeps ucids id md
                   with
                   | Not_changing_calling_convention => []
                   | Changing_calling_convention _ rds =>
                     [(ret, map is_kept rds)]
                   end)
                  body
                = true).
      { intros id params mc ret exn md body0 Hc.
        rewrite forallb_forall in Hprs. exact (Hprs _ Hc). }
      assert (Hused : ∀ id c, Bind_code id c ∈ bs ->
                is_code_id_used sol id = true -> lookup id cds1 <> None).
      { intros id c Hc Hu. unfold cds1, P1'.
        apply (prepare_fold_lookup_some id
                 (rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind_cc]. rewrite Hu. reflexivity. }
      assert (Hkr2 : ∀ id params mc ret exn md body,
                Bind_code id (Code params mc ret exn md body) ∈ bs ->
                ret_code sol ucids cc cdeps id params ret exn md
                ∧ ∀ cd1 cd, lookup id cds1 = Some cd1 ->
                    lookup id cds = Some cd ->
                    ret_lengths
                      (code_calling_convention_change sol cc cdeps ucids id md)
                      cd1 cd).
      { intros id params mc ret exn md cbody Hc.
        destruct (Hkr id params mc ret exn md cbody Hc) as (_ & Hrc & Hrl).
        split; [ exact Hrc | ]. intros cd1 cd L1 L0.
        destruct (prepare_fold_code_return id cd1 bs1 start_acc L1)
          as [(c1 & Hc1 & Hl1) | Hl1]; [ | discriminate Hl1 ].
        destruct (prepare_fold_code_return id cd bs start_acc L0)
          as [(c & Hc' & Hl) | Hl]; [ | discriminate Hl ].
        destruct (rbind_cc_in F sol cc cdeps pdc ucids codes ff bs id c1 Hc1)
          as (c0 & Hc0 & ->).
        rewrite (nodup_code_bound bs id c0 c Hnd Hc0 Hc') in Hl1.
        rewrite <- (nodup_code_bound bs id _ c Hnd Hc Hc') in Hl1, Hl.
        unfold ret_lengths. rewrite Hl1, Hl.
        cbn [rebuild_code_cc]. cbv zeta.
        destruct (code_calling_convention_change sol cc cdeps ucids id md)
          as [ | pds rds]; unfold code_result_kinds, code_result_arity;
          [ reflexivity | ].
        cbn [changed_code_metadata_with changed_code_metadata cm_result_arity
             arity_of_decisions unarize flat_map unarize_component].
        rewrite unarize_singletons, app_nil_r.
        split; [ reflexivity | symmetry; exact Hrl ]. }
      assert (Henvs : envs_ok pres ucids env1 env).
      { split; [ reflexivity | split; [ reflexivity | split ] ].
        - cbn [env1 env unit_env env_value_slots_to_keep
               projected_value_slots].
          intros w Hw. apply in_app_or in Hw as [Hw | Hw]; apply in_or_app.
          + left. exact (rbind_cc_pvs F sol cc cdeps pdc ucids codes ff bs
                           Hpb w Hw).
          + right. exact (P2 w Hw).
        - cbn [env1 env unit_env env_unit_code_ids static_names].
          unfold bs1. rewrite rbind_cc_code_ids, Hstb, Hstb1. split;
            [ reflexivity | ].
          unfold ucids. cbn [static_names]. rewrite Hstb.
          rewrite code_ids_of_bindings. reflexivity. }
      set (B1 := List.fold_left (fun a b => traverse_binding env1 b a) bs1 P1').
      set (B0 := List.fold_left (fun a b => traverse_binding env b a) bs P0).
      destruct (step_traverse_bindings_rt F sol pdc pres ucids prepared ff cc
                  cdeps codes cds1 cds (acc_facts A) AP args_cond Hacc Hcode
                  Hargs Hch env1 env bs r1 P1' P0 (proj1 S1) Hcds1 Hpb
                  Hprb Hkr2 Hused Hcob' Henvs)
        as (r2 & S2).
      { unfold A. fold env. cbn [traverse].
        rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)). fold P0.
        eapply incl_tran; [ | apply grows_facts, grows_unit_end ].
        apply grows_facts. apply (proj1 grows_traverse). exact Hb. }
      fold B1 B0 in S2.
      destruct S1 as (_ & He1 & Hk1). destruct S2 as (Hs2 & He2 & Hk2).
      destruct (step_body_end_rt F sol pdc pres ucids prepared ff cc cdeps
                  codes cds1 cds (acc_facts A) AP args_cond Hacc Hcode Hargs
                  Hch env1 env body (bind_variables empty_env []) r2 B1 B0
                  syms (unit_exn u) (unit_return u) Hb eq_refl eq_refl Hprb0
                  Hcob Hs2)
        as (r3 & Hs3).
      + exact (cds_le_ext _ _ _ _ _ _ He2 Hk2 Hcds1).
      + exact (ext_trans _ _ _ _ _ Hk1 He1 He2).
      + assert (E3 : acc_next start_acc = 3%positive) by reflexivity.
        unfold B1, bs1 in *. lia.
      + reflexivity.
      + reflexivity.
      + reflexivity.
      + exact Henvs.
      + unfold A. fold env. cbn [traverse].
        rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)).
        reflexivity.
      + exists r3, cds1, cds. split; [ exact Hs3 | ].
        unfold syms. cbn [static_names]. unfold bs1.
        rewrite rbind_cc_symbols, Hstb, Hstb1. reflexivity.
    - assert (Hst : ∀ f, static_names f e = [])
        by (intros f; exact (proj1 (static_names_plain f) e Hplain)).
      destruct (proj1 (rebuilt_plain_cc F sol pdc ucids ff cc cdeps codes) e
                  Hplain empty_env eq_refl) as [P1 P2].
      assert (Hst1 : ∀ f, static_names f e1 = [])
        by (intros f; exact (proj1 (static_names_plain f) e1 P1)).
      destruct (step_body_end_rt F sol pdc pres ucids prepared ff cc cdeps
                  codes [] [] (acc_facts A) AP args_cond Hacc
                  (fun id _ H => H) Hargs Hch
                  (unit_env flag u e1) (unit_env flag u e) e empty_env []
                  start_acc start_acc syms (unit_exn u) (unit_return u)
                  Hplain eq_refl eq_refl) as (r & Hs).
      + destruct e; try exact Hpr. discriminate Hplain.
      + rewrite (unit_calls_ok_term args_cond e Hplain) in Hco. exact Hco.
      + apply sim_start.
      + intros id cd1 L. discriminate L.
      + apply ext_refl.
      + cbn. lia.
      + reflexivity.
      + reflexivity.
      + reflexivity.
      + split; [ reflexivity | split; [ reflexivity | split; [ exact P2 | ] ] ].
        cbn [unit_env env_unit_code_ids]. unfold ucids.
        rewrite !Hst, Hst1. split; reflexivity.
      + reflexivity.
      + exists r, [], []. split; [ exact Hs | ]. unfold syms.
        rewrite Hst, Hst1. reflexivity. }
  destruct Core as (r & X1 & X & Hs & Esyms).
  exists r, (acc_facts (unit_end syms (traverse (unit_env flag u e1) e1
                                         start_acc))), (acc_facts A).
  split; [ exact HF | split ].
  - rewrite (traverse_unit_eq flag u e1), Esyms. reflexivity.
  - split; [ exact (sim_keys _ _ _ _ _ _ _ Hs)
           | exact (sim_facts _ _ _ _ _ _ _ Hs) ].
Qed.

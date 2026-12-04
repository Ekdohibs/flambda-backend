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


(* The induction of FlambdaReaperUnboxingRefinesWithin5SimProofs.v over
   the relation of FlambdaReaperUnboxingRefinesWithin10PoisProofs.v, with
   a condition per argument ([AP] a condition on nodes in place of a
   proposition): a copy of that file, which needs no review either; the
   instances of the condition are [fun _ => True] and [fun _ => False] in
   place of [True] and [False]. *)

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
  FlambdaReaperUnboxingRefinesWithin10PoisProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation in_unused := in_unused (only parsing).
  Abbreviation P_alias_U := P_alias_U (only parsing).
  Abbreviation unused_alias := unused_alias (only parsing).
  Abbreviation unused_use := unused_use (only parsing).
  Abbreviation P_has_usage := P_has_usage (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation P_any_source_U := P_any_source_U (only parsing).
  Abbreviation nodes_accessor := nodes_accessor (only parsing).
  Abbreviation P_any_source_false := P_any_source_false (only parsing).
  Abbreviation P_has_source_S := P_has_source_S (only parsing).
End W3P.

(* ======================================================================== *)
(* Helpers                                                                  *)
(* ======================================================================== *)

Lemma env_rel_incl (K K' : list continuation) (masks : finite_map (list bool))
    (r : list (node * node)) (k : positive) (env1 env : traverse_env) :
  incl K' K -> env_rel K masks r k env1 env -> env_rel K' masks r k env1 env.
Proof.
  intros Hi H. constructor; try apply H.
  intros c Hc. exact (er_conts _ _ _ _ _ _ H c (Hi c Hc)).
Qed.

Lemma grows_next (a a' : acc) :
  grows a a' -> (acc_next a <= acc_next a')%positive.
Proof. intros (_ & _ & _ & _ & _ & H). exact H. Qed.

Lemma grows_facts (a a' : acc) :
  grows a a' -> incl (acc_facts a) (acc_facts a').
Proof. intros (H & _). exact H. Qed.

Lemma in_without_other (c k : continuation) (l : list continuation) :
  c ∈ l -> c <> k -> c ∈ without [k] l.
Proof.
  intros Hc Hne. apply among_In. rewrite among_without.
  apply andb_true_iff. split; [ apply among_In; exact Hc | ].
  rewrite among_cons. cbn [among]. unfold among. cbn.
  destruct (Pos.eqb c k) eqn:E; [ apply Pos.eqb_eq in E; contradiction | ].
  reflexivity.
Qed.

Lemma in_without_not (c : continuation) (ks l : list continuation) :
  c ∈ l -> c ∉ ks -> c ∈ without ks l.
Proof.
  intros Hc Hn. apply among_In. rewrite among_without.
  apply andb_true_iff. split; [ apply among_In; exact Hc | ].
  destruct (among c ks) eqn:E; [ | reflexivity ].
  apply among_In in E. contradiction.
Qed.

Lemma lookup_map_pairs {A B : Type} (g : A -> B) (c : positive)
    (l : list (positive * A)) :
  lookup c (map (fun '(k, h) => (k, g h)) l) = option_map g (lookup c l).
Proof.
  induction l as [ | [k h] l IH]; [ reflexivity | ].
  cbn [map]. rewrite !lookup_cons. destruct (Pos.eqb c k); [ reflexivity | ].
  exact IH.
Qed.

Lemma tconts_add_rec_conts (env : traverse_env)
    (handlers : list (continuation * continuation_handler)) :
  tconts (add_rec_conts env handlers)
  = map (fun '(k, h) => (k, handler_params h)) handlers ++ tconts env.
Proof.
  induction handlers as [ | [k h] handlers IH]; [ reflexivity | ].
  cbn [add_rec_conts fold_right map app]. cbn [add_cont tconts].
  f_equal. exact IH.
Qed.

Lemma add_rec_conts_fields (env : traverse_env)
    (handlers : list (continuation * continuation_handler)) :
  env_current_code_id (add_rec_conts env handlers) = env_current_code_id env
  ∧ env_should_preserve_direct_calls (add_rec_conts env handlers)
    = env_should_preserve_direct_calls env
  ∧ env_value_slots_to_keep (add_rec_conts env handlers)
    = env_value_slots_to_keep env
  ∧ env_unit_code_ids (add_rec_conts env handlers) = env_unit_code_ids env.
Proof.
  induction handlers as [ | [k h] handlers IH]; [ auto | ].
  cbn [add_rec_conts fold_right]. cbn [add_cont]. exact IH.
Qed.

Lemma kept_handler_metadata_exn (mask : list bool) (params : list variable)
    (md : handler_metadata) :
  hm_is_exn_handler (kept_handler_metadata None mask params md)
  = hm_is_exn_handler md.
Proof.
  unfold kept_handler_metadata, with_params_kinds.
  destruct (hm_is_exn_handler md) eqn:E; rewrite ?E; reflexivity.
Qed.

Lemma projections_one (x : variable) (slot f : function_slot) (id : code_id)
    (vs : list (value_slot * simple)) (body : expr) :
  projections_of_set x (Closure_of_set slot [(f, id)] vs) body = [].
Proof.
  unfold projections_of_set, other_slots.
  destruct (Pos.eqb f slot); destruct body; reflexivity.
Qed.

Lemma mask_arguments_le (en : rebuild_env) (mask : list bool)
    (args : list simple) :
  Forall2 (arg_le (fun _ => True)) (mask_arguments en mask args) args.
Proof.
  revert mask. induction args as [ | s args IH]; intros mask;
    [ destruct mask; constructor | ].
  destruct mask as [ | keep mask]; cbn [mask_arguments];
    constructor; try apply IH.
  - left. reflexivity.
  - destruct keep; [ left; reflexivity | ].
    destruct s; cbn; [ right; split; [ exact I | eexists; reflexivity ]
                     | right; split; [ exact I | eexists; reflexivity ]
                     | left; reflexivity ].
Qed.

Lemma rebuild_arguments_le (F : facts) (sol : solution) (en : rebuild_env)
    (ap : apply_expr) :
  Forall2 (arg_le (fun _ => True)) (rebuild_arguments F sol en ap) (ap_args ap).
Proof.
  unfold rebuild_arguments.
  destruct (ap_callee ap); try apply mask_arguments_le.
  induction (ap_args ap) as [ | s args IH]; constructor; [ | exact IH ].
  destruct (rewrite_simple_le sol en s) as [H | [(c0 & H) _]];
    [ left; exact H | right; split; [ exact I | exists c0; exact H ] ].
Qed.

Lemma mask_arguments_kept (en : rebuild_env) (mask : list bool)
    (args : list simple) :
  forallb (fun keep => keep) mask = true -> mask_arguments en mask args = args.
Proof.
  revert mask. induction args as [ | s args IH]; intros mask H;
    [ destruct mask; reflexivity | ].
  destruct mask as [ | keep mask]; cbn [mask_arguments].
  - f_equal. apply (IH []). reflexivity.
  - cbn [forallb] in H. apply andb_true_iff in H as [H1 H2]. subst keep.
    f_equal. exact (IH mask H2).
Qed.

(* The arguments of a call whose arguments the rebuild keeps. *)
Lemma rebuild_arguments_kept (F : facts) (sol : solution) (en : rebuild_env)
    (ap : apply_expr) :
  args_kept F sol ap = true -> rebuild_arguments F sol en ap = ap_args ap.
Proof.
  unfold args_kept, rebuild_arguments. destruct (ap_callee ap);
    [ | | discriminate ]; intros H; apply mask_arguments_kept;
    destruct (ap_call_kind ap); exact H.
Qed.

Lemma forall2_arg_le_refl (A : node -> Prop) (l : list simple) :
  Forall2 (arg_le A) l l.
Proof. induction l; constructor; [ left; reflexivity | exact IHl ]. Qed.

(* ======================================================================== *)
(* The induction                                                            *)
(* ======================================================================== *)

Section Induction.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
(* The code ids of the unit, and those that it binds to code. *)
Variable ucids : list code_id.
Variable prepared : list code_id.
Variable ff : positive.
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
(* The arguments of a call of the terms, rebuilt. *)
Hypothesis Hargs : ∀ en ap, args_cond ap = true ->
  Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap).

Local Abbreviation rb := (rebuild_expr F sol pdc ucids ff None).
Local Abbreviation rh := (rebuild_handler F sol pdc ucids ff None).
Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

Lemma call_kind_kept_rel (ck1 ck : call_kind) :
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

Lemma stepped_alone (r : list (node * node)) (a1 a a' : acc) :
  sim r a1 a -> grows a a' -> stepped r a1 r a1 a'.
Proof.
  intros Hs Hg. apply stepped_same; [ | lia ].
  eapply sim_grow; [ exact Hs | exact Hg ].
Qed.

Lemma stepped_then (r r' : list (node * node)) (a1 a1' a' : acc) :
  (∃ r', stepped r a1 r' a1' a') -> ∃ r', stepped r a1 r' a1' a'.
Proof. exact (fun H => H). Qed.

(* What the induction carries for a term [e]. *)
Definition step_expr (e : expr) : Prop :=
  ∀ (en : rebuild_env) (env1 env : traverse_env) (r : list (node * node))
    (a1 a : acc),
    env_projections en = [] ->
    plain_rebuild_expr F sol pdc pres ucids prepared (rconts en) e = true ->
    sim r a1 a ->
    env_rel (free_continuations_of_expr (rb en e)) (rconts en) r (acc_next a1)
      env1 env ->
    env_should_preserve_direct_calls env = pres ->
    env_unit_code_ids env = ucids ->
    incl (acc_facts (traverse env e a)) Lfin ->
    calls_ok args_cond e = true ->
    ∃ r', stepped r a1 r' (traverse env1 (rb en e) a1) (traverse env e a).

Definition step_handler (h : continuation_handler) : Prop :=
  ∀ (en : rebuild_env) (dead_check : bool) (mask : list bool)
    (env1 env : traverse_env) (r : list (node * node)) (a1 a : acc),
    env_projections en = [] ->
    plain_rebuild_handler F sol pdc pres ucids prepared (rconts en) h = true
    -> sim r a1 a ->
    env_rel (free_continuations_of_handler (rh en dead_check mask h))
      (rconts en) r (acc_next a1) env1 env ->
    env_should_preserve_direct_calls env = pres ->
    env_unit_code_ids env = ucids ->
    incl (acc_facts (traverse_handler env h a)) Lfin ->
    handler_calls_ok args_cond h = true ->
    ∃ r', stepped r a1 r'
            (traverse_handler env1 (rh en dead_check mask h) a1)
            (traverse_handler env h a).


Lemma named_cases (kind : flambda_kind) (d : named) :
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

Lemma rebuild_let_other (en : rebuild_env) (x : variable)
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
  intros Hpr Hc Hs. cbn [rebuild_expr].
  assert (Hnp : is_pending_projection en x d = false)
    by (unfold is_pending_projection; rewrite Hpr; destruct d; reflexivity).
  rewrite Hnp. destruct d; try reflexivity;
    [ exfalso; eapply Hs; reflexivity | exfalso; eapply Hc; reflexivity ].
Qed.

Lemma rebuild_let_closure (en : rebuild_env) (x : variable)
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
  intros Hpr. cbn [rebuild_expr].
  assert (Hnp : is_pending_projection en x
                  (Closure_of_set slot [(f, id)] vs) = false)
    by (unfold is_pending_projection; rewrite Hpr; reflexivity).
  rewrite Hnp, projections_one. cbn [existsb]. rewrite !orb_false_r.
  reflexivity.
Qed.

Lemma rebuild_apply_plain (en : rebuild_env) (ap : apply_expr) :
  call_conts_kept (rconts en) ap = true ->
  rb en (Apply ap) = Invalid
  ∨ rb en (Apply ap)
    = Apply {| ap_callee := ap_callee ap;
               ap_call_kind := rewrite_call_kind F sol pdc ucids ap;
               ap_args := rebuild_arguments F sol en ap;
               ap_continuation := ap_continuation ap;
               ap_exn_continuation := ap_exn_continuation ap;
               ap_exn_extra_args := rebuild_exn_extra_args sol en ap;
               ap_args_arity := ap_args_arity ap;
               ap_return_arity := ap_return_arity ap |}.
Proof.
  intros H. cbn [rebuild_expr]. unfold rebuild_apply.
  destruct (_ || _); [ left; reflexivity | right ].
  unfold make_apply_wrapper. cbn [ap_continuation].
  unfold call_conts_kept in H.
  destruct (lookup (ap_continuation ap) (rconts en)) as [mask | ];
    [ | reflexivity ].
  apply andb_true_iff in H as [H _]. rewrite H. reflexivity.
Qed.

Lemma value_used (x : variable) (kind : flambda_kind) :
  value_or_naked kind = true -> is_var_used sol x kind = true ->
  s_has_usage sol (Node_variable x) = true.
Proof. destruct kind; cbn; auto; discriminate. Qed.

Lemma value_source (x : variable) (kind : flambda_kind) :
  value_or_naked kind = true -> is_dead_var sol x kind = false ->
  s_has_source sol (Node_variable x) = true.
Proof.
  destruct kind; cbn; intros Hv H; try discriminate Hv;
    apply negb_false_iff in H; exact H.
Qed.

Lemma step_fold_handlers (env1 env : traverse_env)
    (masks : finite_map (list bool)) (K : list continuation)
    (G : continuation_handler -> continuation_handler)
    (handlers : list (continuation * continuation_handler)) :
  (∀ k h, (k, h) ∈ handlers -> plain_handler h = true) ->
  (∀ k h, (k, h) ∈ handlers -> ∀ r a1 a,
     sim r a1 a ->
     env_rel (free_continuations_of_handler (G h)) masks r (acc_next a1)
       env1 env ->
     incl (acc_facts (traverse_handler env h a)) Lfin ->
     ∃ r', stepped r a1 r' (traverse_handler env1 (G h) a1)
             (traverse_handler env h a)) ->
  ∀ r a1 a,
    sim r a1 a -> env_rel K masks r (acc_next a1) env1 env ->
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
    + eapply env_rel_incl; [ | exact Henv ].
      intros c Hc. apply HK. apply in_or_app. left. exact Hc.
    + eapply incl_tran; [ apply grows_facts, Hrest | exact Hinc ].
    + destruct (IH (fun k' h' H => Hpl k' h' (or_intror H))
                  (fun k' h' H => Hstep k' h' (or_intror H)) r1 _ _
                  (proj1 S1)) as (r2 & S2).
      * eapply env_rel_stepped; [ exact Henv | exact S1 ].
      * intros c Hc. apply HK. apply in_or_app. right. exact Hc.
      * exact Hinc.
      * exists r2. eapply stepped_trans; [ exact S1 | exact S2 ].
Qed.

Lemma step_traverse :
  (∀ e, plain_expr e = true -> step_expr e)
  ∧ (∀ h, plain_handler h = true -> step_handler h).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> step_expr e)
           (fun h => plain_handler h = true -> step_handler h)).
  - (* Let *)
    intros x kind d body IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco.
    cbn [calls_ok] in Hco. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hn Hb].
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hd Hpl].
    cbn [traverse] in Hinc |- *.
    pose proof (proj1 grows_traverse body Hb env (traverse_named env x d a))
      as Gb.
    assert (Hinc0 : incl (acc_facts (traverse_named env x d a)) Lfin)
      by (eapply incl_tran; [ apply grows_facts; exact Gb | exact Hinc ]).
    destruct (named_cases kind d Hn)
      as [(slot & f & id & vs & -> & Hvn) | (Hnc & Hns)].
    + rewrite (rebuild_let_closure en x kind slot f id vs body Hpr)
        in Henv |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r. apply (stepped_alone r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- cbn [traverse free_continuations_of_expr] in Henv |- *.
           cbn in Hd. rewrite (value_used x kind Hvn Eused) in Hd.
           cbn in Hd. rewrite andb_true_r in Hd.
           pose proof (step_closure sol AP cds1 cds r a1 a env1 env en x slot
                         f id vs (set_closure_nodes F (Node_variable x)) Hs
                         (er_slots _ _ _ _ _ _ Henv) (Hcode id Hd)
                         (value_source x kind Hvn Edead)) as Hs1.
           pose proof (grows_next _ _ (grows_traverse_named env1 x
             (rebuild_set sol en (set_closure_nodes F (Node_variable x))
                (Closure_of_set slot [(f, id)] vs)) a1)) as Hk1.
           destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r _ _
                       eq_refl Hpl Hs1
                       (env_rel_ext _ _ _ _ _ _ _ _ (ext_refl r _) Hk1 Henv)
                       Hpres Hucids Hinc Hco) as (r' & S).
           exists r'. eapply stepped_trans; [ | exact S ].
           apply stepped_same; [ exact Hs1 | exact Hk1 ].
        -- destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r a1
                       (traverse_named env x _ a) eq_refl Hpl
                       (sim_grow _ _ _ _ _ _ _ _ Hs
                          (grows_traverse_named _ _ _ _))
                       Henv Hpres Hucids Hinc Hco) as (r' & S).
           exists r'. exact S.
    + rewrite (rebuild_let_other en x kind d body Hpr Hnc Hns) in Henv |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r. apply (stepped_alone r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- cbn [traverse free_continuations_of_expr] in Henv |- *.
           assert (Hbox : ∀ bn args, d = Prim (Unary (Box_number bn)) args ->
                     s_field_used sol (Node_variable x) (Field_boxed_number bn)
                     = true).
           { intros bn args ->. cbn in Hn, Hd.
             rewrite (value_used x kind Hn Eused) in Hd. exact Hd. }
           pose proof (step_named sol AP cds1 cds r a1 a env1 env en x kind d Hs
                         (er_code _ _ _ _ _ _ Henv) Hn Hnc Eused Hbox
                         (fun f s Hin Hu => Hacc _ _ _ (Hinc0 _ Hin) Hu)
                         Edead)
             as Hs1.
           pose proof (grows_next _ _ (grows_traverse_named env1 x
                                         (rebuild_named sol en x d) a1)) as Hk1.
           destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r _ _
                       eq_refl Hpl Hs1
                       (env_rel_ext _ _ _ _ _ _ _ _ (ext_refl r _) Hk1 Henv)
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
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hph Hpb].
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
      { eapply env_rel_incl; [ | exact Henv ].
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
                 (er_code _ _ _ _ _ _ Henv)
                 (kept_handler_metadata_exn mask params md)). }
      set (c1 := exn_handler_deps env1 h1 b1) in *.
      assert (Hk2 : (acc_next b1 <= acc_next c1)%positive)
        by apply grows_next, grows_exn_handler.
      pose proof (env_rel_ext _ _ _ _ _ _ _ _ He1
                    (Pos.le_trans _ _ _ Hk1 Hk2) Henv) as Henv1.
      assert (Henv_b : env_rel (free_continuations_of_expr (rb en_b body))
                         (rconts en_b) r1 (acc_next c1)
                         (add_cont env1 k (handler_params h1)) env_b).
      { constructor.
        - intros c0 Hc0. unfold en_b, env_b.
          cbn [bind_continuations add_cont FlambdaReaperRebuild.env_conts
               FlambdaReaperTraversal.env_conts app].
          rewrite !lookup_cons. destruct (Pos.eqb c0 k) eqn:E.
          + exists params. split; reflexivity.
          + apply (er_conts _ _ _ _ _ _ Henv1 c0). apply in_or_app. right.
            apply in_without_other; [ exact Hc0 | ].
            intros ->. rewrite Pos.eqb_refl in E. discriminate.
        - exact (er_code _ _ _ _ _ _ Henv1).
        - exact (er_pres _ _ _ _ _ _ Henv1).
        - exact (er_slots _ _ _ _ _ _ Henv1).
        - exact (er_ucids _ _ _ _ _ _ Henv1). }
      destruct (IH Hb en_b (add_cont env1 k (handler_params h1)) env_b r1 c1 c
                  eq_refl Hpb Hs2 Henv_b Hpres Hucids Hinc Hco)
        as (r3 & S3).
      exists r3. eapply stepped_trans; [ | exact S3 ].
      split; [ exact Hs2 | split; [ exact He1 | lia ] ].
    + assert (Hs' : sim r a1 c).
      { eapply sim_grow; [ exact Hs | eapply grows_trans; [ exact Gh
                                                          | exact Ge ] ]. }
      assert (Henv_b : env_rel (free_continuations_of_expr (rb en_b body))
                         (rconts en_b) r (acc_next a1) env1 env_b).
      { constructor; try exact (er_code _ _ _ _ _ _ Henv);
          try exact (er_pres _ _ _ _ _ _ Henv);
          try exact (er_slots _ _ _ _ _ _ Henv);
          try exact (er_ucids _ _ _ _ _ _ Henv).
        intros c0 Hc0. unfold en_b, env_b.
        cbn [bind_continuations add_cont FlambdaReaperRebuild.env_conts
             FlambdaReaperTraversal.env_conts app].
        assert (E : Pos.eqb c0 k = false).
        { destruct (Pos.eqb c0 k) eqn:E; [ | reflexivity ].
          apply Pos.eqb_eq in E. subst c0. apply among_In in Hc0.
          rewrite Hc0 in Ek. discriminate. }
        rewrite !lookup_cons, E. exact (er_conts _ _ _ _ _ _ Henv c0 Hc0). }
      exact (IH Hb en_b env1 env_b r a1 c eq_refl Hpb Hs' Henv_b Hpres Hucids
               Hinc Hco).
  - (* Let_cont_recursive *)
    intros handlers body IHh IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco.
    cbn [calls_ok] in Hco. apply andb_true_iff in Hco as [Hcohs Hco].
    rewrite forallb_forall in Hcohs.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hphs Hpb].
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
    assert (Hin : env_rel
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
          exists params. split; reflexivity.
        + apply (er_conts _ _ _ _ _ _ Henv). apply in_without_not;
            [ exact Hc | ].
          fold hs1. rewrite Hfst. exact (lookup_none_not_in c handlers Lc).
      - unfold env1', env'. rewrite E1, E1'. exact (er_code _ _ _ _ _ _ Henv).
      - unfold env1', env'. rewrite E2, E2'. exact (er_pres _ _ _ _ _ _ Henv).
      - unfold env1', env'. rewrite E3, E3'. exact (er_slots _ _ _ _ _ _ Henv).
      - unfold env1', env'. rewrite E4, E4'.
        exact (er_ucids _ _ _ _ _ _ Henv). }
    set (fold1 := List.fold_left (fun a '(_, h) => traverse_handler env1' h a)
                    hs1 a1).
    set (fold0 := List.fold_left (fun a '(_, h) => traverse_handler env' h a)
                    handlers a) in *.
    assert (Gb : grows fold0 (traverse env' body fold0))
      by (apply (proj1 grows_traverse); exact Hb).
    destruct (step_fold_handlers env1' env' (rconts en')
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
      * eapply env_rel_incl;
          [ | eapply env_rel_stepped; [ exact Hin | exact S1 ] ].
        intros c Hc. apply in_or_app. right. exact Hc.
      * unfold env'. rewrite E2'. exact Hpres.
      * unfold env'. rewrite E4'. exact Hucids.
      * exact Hinc.
      * exact Hco.
      * exists r2. eapply stepped_trans; [ exact S1 | exact S2 ].
  - (* Apply *)
    intros ap _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc Hco.
    cbn [calls_ok] in Hco.
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hkept Hck].
    destruct (rebuild_apply_plain en ap Hkept) as [E | E];
      rewrite E in Henv |- *; cbn [traverse] in Hinc |- *.
    + exists r. apply (stepped_alone r a1 a);
        [ exact Hs | apply grows_traverse_apply ].
    + cbn [free_continuations_of_expr] in Henv.
      apply (step_apply sol AP cds1 cds _ (rconts en) en r a1 a env1 env ap _ Hs
               Henv eq_refl); cbn [ap_callee ap_args_arity ap_continuation
                                   ap_exn_continuation ap_return_arity
                                   ap_exn_extra_args ap_args ap_call_kind];
        try reflexivity.
      * left. reflexivity.
      * right. left. reflexivity.
      * exact Hkept.
      * exact (Hargs en ap Hco).
      * rewrite Hpres, Hucids. apply call_kind_kept_rel. exact Hck.
  - (* Apply_cont *)
    intros ac _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc _.
    change (rb en (Apply_cont ac)) with (rebuild_apply_cont sol en ac)
      in Henv |- *.
    unfold rebuild_apply_cont in Henv |- *.
    destruct (rewrite_apply_cont sol en ac) as [ac1 | ] eqn:E;
      cbn [traverse free_continuations_of_expr] in Henv, Hinc |- *.
    + apply (step_apply_cont sol AP cds1 cds _ _ en r a1 a env1 env ac ac1 Hs
               Henv
               eq_refl); [ | exact E ].
      rewrite <- (rewrite_apply_cont_continuation sol en ac ac1 E).
      left. reflexivity.
    + exists r. apply (stepped_alone r a1 a);
        [ exact Hs | apply grows_apply_cont_deps ].
  - (* Switch *)
    intros s arms _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc _.
    change (rb en (Switch s arms)) with (rebuild_switch sol en s arms)
      in Henv |- *.
    unfold rebuild_switch in Henv |- *.
    destruct (Keyed.is_empty _) eqn:E;
      cbn [traverse free_continuations_of_expr] in Henv, Hinc |- *.
    + exists r. apply (stepped_alone r a1 a);
        [ exact Hs | apply grows_traverse_switch ].
    + apply (step_switch sol AP cds1 cds _ _ en r a1 a env1 env s arms Hs Henv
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
    cbn [plain_handler] in Hp. cbn [plain_rebuild_handler] in Hpl.
    cbn [rebuild_handler traverse_handler free_continuations_of_handler]
      in Henv, Hinc |- *.
    destruct (dc && existsb _ _).
    + exists r. apply (stepped_alone r a1 a); [ exact Hs | ].
      exact (proj1 grows_traverse hb Hp env a).
    + exact (IH Hp (bind_variables en _) env1 env r a1 a eq_refl Hpl Hs Henv
               Hpres Hucids Hinc Hco).
Qed.

End Induction.

(* ======================================================================== *)
(* The code deps                                                            *)
(* ======================================================================== *)

Lemma in_indexed_renamed (r : list (node * node)) (ps1 ps : list node)
    (i : nat) (p1 : node) :
  map (renamed r) ps1 = ps -> (i, p1) ∈ indexed ps1 ->
  (i, renamed r p1) ∈ indexed ps.
Proof. intros <- H. exact (indexed_in_map (renamed r) ps1 i p1 H). Qed.

Lemma below_indexed (k : positive) (ps : list node) (i : nat) (p : node) :
  all_below k ps -> (i, p) ∈ indexed ps -> below k p.
Proof. intros H Hin. exact (H p (indexed_in _ _ _ _ Hin)). Qed.

Section Prepare.

Variable sol : solution.
Variable AP : node -> Prop.
(* The code deps of the two runs before the code is added. *)
Variables X1 X : finite_map code_dep.

Local Abbreviation sim := (sim sol AP X1 X).
Local Abbreviation stepped := (stepped sol AP X1 X).

Lemma sim_add_in (r : list (node * node)) (a1 a : acc) (L1 L : list fact) :
  sim r a1 a ->
  (∀ g, g ∈ L1 ->
     rename_fact r g ∈ L ∧ all_below (acc_next a1) (fact_nodes g)) ->
  sim r (add_facts L1 a1) (add_facts L a).
Proof.
  intros Hs H. apply sim_add; [ exact Hs | ]. intros g Hg.
  destruct (H g Hg) as [H1 H2]. split; [ | exact H2 ].
  apply fact_ok_here. exact H1.
Qed.

(* The nodes of the two runs, related by the renaming, below the
   counter. *)
Definition nodes_rel (r : list (node * node)) (k : positive)
    (l1 l : list node) : Prop :=
  map (renamed r) l1 = l ∧ all_below k l1.

Definition node_rel (r : list (node * node)) (k : positive) (n1 n : node)
    : Prop :=
  renamed r n1 = n ∧ below k n1.

Lemma nodes_rel_ext (r r' : list (node * node)) (k k' : positive)
    (l1 l : list node) :
  ext r r' k -> (k <= k')%positive -> nodes_rel r k l1 l ->
  nodes_rel r' k' l1 l.
Proof.
  intros He Hk [H1 H2]. split; [ | exact (all_below_mono _ _ _ Hk H2) ].
  rewrite (map_renamed_ext r r' k l1 He H2). exact H1.
Qed.

Lemma node_rel_ext (r r' : list (node * node)) (k k' : positive)
    (n1 n : node) :
  ext r r' k -> (k <= k')%positive -> node_rel r k n1 n ->
  node_rel r' k' n1 n.
Proof.
  intros He Hk [H1 H2]. split; [ | exact (below_mono _ _ _ Hk H2) ].
  rewrite (He _ H2). exact H1.
Qed.

Lemma step_known_witness (r : list (node * node)) (a1 a a1' a' : acc)
    (id : code_id) (ps1 ps rs1 rs : list node) (x1 x w1 w : node) :
  sim r a1 a -> nodes_rel r (acc_next a1) ps1 ps ->
  nodes_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  create_known_arity_call_witness id ps1 rs1 x1 a1 = (w1, a1') ->
  create_known_arity_call_witness id ps rs x a = (w, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ node_rel r' (acc_next a1') w1 w.
Proof.
  intros Hs Hp Hr Hx E1 E.
  unfold create_known_arity_call_witness in E1, E.
  destruct (fresh a1) as [v1 b1] eqn:F1, (fresh a) as [v b] eqn:F0.
  injection E1 as <- <-. injection E as <- <-.
  destruct (step_fresh sol AP X1 X r a1 a b1 b v1 v Hs F1 F0)
    as (r1 & (Hs1 & He1 & Hk1) & Hv & Hbv).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys.
  destruct (nodes_rel_ext _ _ _ _ _ _ He1 Hk1 Hp) as [Rp Bp].
  destruct (nodes_rel_ext _ _ _ _ _ _ He1 Hk1 Hr) as [Rr Br].
  destruct (node_rel_ext _ _ _ _ _ _ He1 Hk1 Hx) as [Rx Bx].
  exists r1. split; [ | split; [ exact Hv | exact Hbv ] ].
  split; [ | split; [ exact He1 | exact Hk1 ] ].
  apply sim_add_in; [ exact Hs1 | ]. intros g Hg.
  apply in_app_or in Hg as [Hg | Hg]; [ | apply in_app_or in Hg as [Hg | Hg] ].
  - apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
    + apply in_or_app. left. apply in_map_iff. exists (i, renamed r1 p1).
      cbn [rename_fact map_fact]. rewrite Hv.
      split; [ reflexivity | exact (in_indexed_renamed _ _ _ _ _ Rp Hin) ].
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact (below_indexed _ _ _ _ Bp Hin) ].
  - apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
    + apply in_or_app. right. apply in_or_app. left. apply in_map_iff.
      exists (i, renamed r1 p1). cbn [rename_fact map_fact]. rewrite Hv.
      split; [ reflexivity | exact (in_indexed_renamed _ _ _ _ _ Rr Hin) ].
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact (below_indexed _ _ _ _ Br Hin) ].
  - destruct Hg as [<- | [<- | []]]; split.
    + apply in_or_app. right. apply in_or_app. right.
      cbn [rename_fact map_fact]. rewrite Hv, Rx. left. reflexivity.
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact Bx ].
    + apply in_or_app. right. apply in_or_app. right.
      cbn [rename_fact map_fact]. rewrite Hv, renamed_code_id' by exact Hkeys.
      right. left. reflexivity.
    + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
        [ exact Hbv | exact I ].
Qed.


Ltac fresh_step r a1 a b1 b x1 x E1 E0 :=
  destruct (FlambdaReaperTraversal.fresh a1) as [x1 b1] eqn:E1,
    (FlambdaReaperTraversal.fresh a) as [x b] eqn:E0.

Lemma step_tupled_witnesses (r : list (node * node)) (a1 a a1' a' : acc)
    (id : code_id) (ps1 ps rs1 rs : list node) (x1 x : node)
    (ws1 ws : list node) :
  sim r a1 a -> nodes_rel r (acc_next a1) ps1 ps ->
  nodes_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  create_unknown_arity_tupled_call_witnesses id ps1 rs1 x1 a1 = (ws1, a1') ->
  create_unknown_arity_tupled_call_witnesses id ps rs x a = (ws, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ nodes_rel r' (acc_next a1') ws1 ws.
Proof.
  intros Hs Hp Hr Hx E1 E.
  unfold create_unknown_arity_tupled_call_witnesses in E1, E.
  destruct (fresh a1) as [w1 b1] eqn:F1, (fresh a) as [w b] eqn:F0.
  destruct (fresh b1) as [u1 c1] eqn:G1, (fresh b) as [u c] eqn:G0.
  destruct (fresh c1) as [v1 d1] eqn:H1, (fresh c) as [v d] eqn:H0.
  injection E1 as <- <-. injection E as <- <-.
  destruct (step_fresh sol AP X1 X r a1 a b1 b w1 w Hs F1 F0)
    as (r1 & S1 & Hw1 & Hbw1).
  destruct (step_fresh sol AP X1 X r1 b1 b c1 c u1 u (proj1 S1) G1 G0)
    as (r2 & S2 & Hu2 & Hbu2).
  destruct (step_fresh sol AP X1 X r2 c1 c d1 d v1 v (proj1 S2) H1 H0)
    as (r3 & S3 & Hv3 & Hbv3).
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S1 S2) as S12.
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S12 S3) as S.
  destruct S as (Hs3 & He & Hk).
  destruct S2 as (_ & He2 & Hk2). destruct S3 as (_ & He3 & Hk3).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs3) as Hkeys.
  destruct (nodes_rel_ext _ _ _ _ _ _ He Hk Hp) as [Rp Bp].
  destruct (nodes_rel_ext _ _ _ _ _ _ He Hk Hr) as [Rr Br].
  destruct (node_rel_ext _ _ _ _ _ _ He Hk Hx) as [Rx Bx].
  destruct (node_rel_ext r1 r3 (acc_next b1) (acc_next d1) w1 w
              (ext_trans _ _ _ _ _ Hk2 He2 He3) ltac:(lia)
              (conj Hw1 Hbw1)) as [Rw Bw].
  destruct (node_rel_ext r2 r3 (acc_next c1) (acc_next d1) u1 u He3 Hk3
              (conj Hu2 Hbu2)) as [Ru Bu].
  exists r3. split; [ | split; [ cbn; rewrite Rw; reflexivity | ] ].
  - split; [ | split; [ exact He | exact Hk ] ].
    apply sim_add_in; [ exact Hs3 | ]. intros g Hg.
    apply in_app_or in Hg as [Hg | Hg].
    + apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
      * apply in_or_app. left. apply in_map_iff. exists (i, renamed r3 p1).
        cbn [rename_fact map_fact]. rewrite Rw.
        split; [ reflexivity | exact (in_indexed_renamed _ _ _ _ _ Rr Hin) ].
      * intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
          [ exact Bw | exact (below_indexed _ _ _ _ Br Hin) ].
    + destruct Hg as [<- | [<- | [<- | Hg]]];
        [ .. | apply in_app_or in Hg as [Hg | Hg] ].
      1-3: split;
        [ apply in_or_app; right; cbn [rename_fact map_fact];
          rewrite ?Rw, ?Ru, ?Rx, ?renamed_code_id' by exact Hkeys;
          cbn; auto
        | intros n Hn; cbn in Hn; destruct Hn as [<- | [<- | []]];
          first [ exact Bw | exact Bu | exact Bx | exact I ] ].
      * apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
        -- apply in_or_app. right. right. right. right. apply in_or_app.
           left. apply in_map_iff. exists (i, renamed r3 p1).
           cbn [rename_fact map_fact]. rewrite Ru.
           split; [ reflexivity
                  | exact (in_indexed_renamed _ _ _ _ _ Rp Hin) ].
        -- intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
             [ exact (below_indexed _ _ _ _ Bp Hin) | exact Bu ].
      * destruct Hg as [<- | [<- | []]]; (split;
          [ apply in_or_app; right; right; right; right; apply in_or_app;
            right; cbn [rename_fact map_fact];
            rewrite ?Ru, ?Hv3, ?renamed_code_id' by exact Hkeys;
            cbn; auto | ]);
          intros n Hn; cbn in Hn; destruct Hn as [<- | [<- | []]];
          first [ exact Bu | exact Hbv3 | exact I ].
  - intros n Hn. destruct Hn as [<- | []]. exact Bw.
Qed.

Definition pw_rel (r : list (node * node)) (k : positive)
    (p1 p : list node * node) : Prop :=
  nodes_rel r k (fst p1) (fst p) ∧ node_rel r k (snd p1) (snd p).

Lemma pw_rel_ext (r r' : list (node * node)) (k k' : positive)
    (p1 p : list node * node) :
  ext r r' k -> (k <= k')%positive -> pw_rel r k p1 p -> pw_rel r' k' p1 p.
Proof.
  intros He Hk [H1 H2].
  split; [ exact (nodes_rel_ext _ _ _ _ _ _ He Hk H1)
         | exact (node_rel_ext _ _ _ _ _ _ He Hk H2) ].
Qed.

Lemma step_witness_deps (id : code_id) (rs1 rs : list node) (x1 x : node) :
  ∀ (pw1 pw : list (list node * node)) (r : list (node * node))
    (a1 a : acc),
    sim r a1 a -> Forall2 (pw_rel r (acc_next a1)) pw1 pw ->
    nodes_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
    ∃ r', stepped r a1 r' (unknown_arity_witness_deps id rs1 x1 pw1 a1)
            (unknown_arity_witness_deps id rs x pw a).
Proof.
  induction pw1 as [ | [f1 w1] rest1 IH];
    intros pw r a1 a Hs Hpw Hr Hx; inversion Hpw as [ | p1 p q1 q Hp Hq ];
    subst.
  - exists r. apply stepped_refl. exact Hs.
  - destruct p as [f w]. destruct Hp as [[Rf Bf] [Rw Bw]]. cbn [fst snd] in *.
    pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
    cbn [unknown_arity_witness_deps].
    assert (Hs1 : sim r
      (add_facts (map (fun '(i, p) => Fact_parameter w1 i p) (indexed f1)
                  ++ [Fact_constructor w1 Field_code_id_of_call_witness
                        (Node_code_id id)]) a1)
      (add_facts (map (fun '(i, p) => Fact_parameter w i p) (indexed f)
                  ++ [Fact_constructor w Field_code_id_of_call_witness
                        (Node_code_id id)]) a)).
    { apply sim_add_in; [ exact Hs | ]. intros g Hg.
      apply in_app_or in Hg as [Hg | Hg].
      - apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
        + apply in_or_app. left. apply in_map_iff. exists (i, renamed r p1).
          cbn [rename_fact map_fact]. rewrite Rw.
          split; [ reflexivity | exact (in_indexed_renamed _ _ _ _ _ Rf Hin) ].
        + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
            [ exact Bw | exact (below_indexed _ _ _ _ Bf Hin) ].
      - destruct Hg as [<- | []]. split.
        + apply in_or_app. right. cbn [rename_fact map_fact].
          rewrite Rw, renamed_code_id' by exact Hkeys. left. reflexivity.
        + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
            [ exact Bw | exact I ]. }
    destruct rest1 as [ | [f1' nw1] rest1'];
      inversion Hq as [ | p1' p' q1' q' Hp' Hq' ].
    + exists r. apply stepped_same; [ | cbn; lia ].
      apply sim_add_in; [ exact Hs1 | ]. intros g Hg.
      destruct Hg as [<- | Hg].
      * split; [ left; cbn [rename_fact map_fact]; rewrite Rw, (proj1 Hx);
                 reflexivity | ].
        intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
          [ exact Bw | exact (proj2 Hx) ].
      * apply in_map_iff in Hg as ([i p1] & <- & Hin). split.
        -- right. apply in_map_iff. exists (i, renamed r p1).
           cbn [rename_fact map_fact]. rewrite Rw.
           split; [ reflexivity
                  | exact (in_indexed_renamed _ _ _ _ _ (proj1 Hr) Hin) ].
        -- intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
             [ exact Bw | exact (below_indexed _ _ _ _ (proj2 Hr) Hin) ].
    + destruct p' as [f' nw]. destruct Hp' as [Hf' [Rnw Bnw]].
      cbn [fst snd] in *.
      match goal with
      | |- context [ let '(_, _) := fresh ?b1 in _ ] =>
        destruct (fresh b1) as [v1 c1] eqn:F1
      end.
      match goal with
      | |- context [ let '(_, _) := fresh ?b in _ ] =>
        destruct (fresh b) as [v c] eqn:F0
      end.
      destruct (step_fresh sol AP X1 X r _ _ c1 c v1 v Hs1 F1 F0)
        as (r1 & (Hs2 & He1 & Hk1) & Hv & Hbv).
      cbn [acc_next add_facts] in Hk1, He1.
      pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys1.
      assert (Rw1 : renamed r1 w1 = w) by (rewrite (He1 _ Bw); exact Rw).
      assert (Rnw1 : renamed r1 nw1 = nw) by (rewrite (He1 _ Bnw); exact Rnw).
      assert (Bw1 : below (acc_next c1) w1) by exact (below_mono _ _ _ Hk1 Bw).
      assert (Bnw1 : below (acc_next c1) nw1)
        by exact (below_mono _ _ _ Hk1 Bnw).
      set (d1 := add_facts _ c1). set (d := add_facts _ c).
      assert (Hs3 : sim r1 d1 d).
      { apply sim_add_in; [ exact Hs2 | ]. intros g Hg.
        destruct Hg as [<- | [<- | []]]; (split;
          [ cbn [rename_fact map_fact]; rewrite ?Rw1, ?Hv, ?Rnw1; cbn; auto
          | ]); intros n Hn; cbn in Hn; destruct Hn as [<- | [<- | []]];
          first [ exact Bw1 | exact Hbv | exact Bnw1 ]. }
      destruct (IH ((f', nw) :: q') r1 d1 d Hs3) as (r2 & S2).
      * constructor.
        -- split; [ exact (nodes_rel_ext r r1 _ _ _ _ He1 Hk1 Hf')
                  | split; assumption ].
        -- eapply Forall2_impl; [ | exact Hq' ].
           intros p1 p Hpp. exact (pw_rel_ext r r1 _ _ _ _ He1 Hk1 Hpp).
      * exact (nodes_rel_ext _ _ _ _ _ _ He1 Hk1 Hr).
      * exact (node_rel_ext _ _ _ _ _ _ He1 Hk1 Hx).
      * exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs3 | split; [ exact He1 | exact Hk1 ] ].
Qed.


Lemma group_by_sizes_map {A B : Type} (f : A -> B) (sizes : list nat) :
  ∀ l, group_by_sizes sizes (map f l) = map (map f) (group_by_sizes sizes l).
Proof.
  induction sizes as [ | n sizes IH]; intros l; [ reflexivity | ].
  cbn. rewrite firstn_map, skipn_map, IH. reflexivity.
Qed.

Lemma group_by_sizes_in {A : Type} (sizes : list nat) :
  ∀ (l g : list A) (x : A), g ∈ group_by_sizes sizes l -> x ∈ g -> x ∈ l.
Proof.
  induction sizes as [ | n sizes IH]; intros l g x Hg Hx; [ destruct Hg | ].
  destruct Hg as [<- | Hg].
  - rewrite <- (firstn_skipn n l). apply in_or_app. left. exact Hx.
  - rewrite <- (firstn_skipn n l). apply in_or_app. right.
    exact (IH _ _ _ Hg Hx).
Qed.

Lemma groups_map (f : node -> node) (arity : arity) (l : list node) :
  at_least_one_group (group_by_parameter arity (map f l))
  = map (map f) (at_least_one_group (group_by_parameter arity l)).
Proof.
  unfold group_by_parameter. rewrite group_by_sizes_map.
  destruct (group_by_sizes _ l); reflexivity.
Qed.

Lemma groups_in (arity : arity) (l g : list node) (x : node) :
  g ∈ at_least_one_group (group_by_parameter arity l) -> x ∈ g -> x ∈ l.
Proof.
  unfold at_least_one_group, group_by_parameter.
  destruct (group_by_sizes _ l) as [ | g0 gs] eqn:E.
  - intros [<- | []] [].
  - rewrite <- E. apply group_by_sizes_in.
Qed.

Lemma forall2_pw_rel (r : list (node * node)) (k : positive)
    (gs1 : list (list node)) (ws1 : list node) :
  (∀ g x, g ∈ gs1 -> x ∈ g -> below k x) -> all_below k ws1 ->
  Forall2 (pw_rel r k) (combine gs1 ws1)
    (combine (map (map (renamed r)) gs1) (map (renamed r) ws1)).
Proof.
  revert ws1. induction gs1 as [ | g1 gs1 IH]; intros ws1 Hg Hw;
    [ constructor | ].
  destruct ws1 as [ | w1 ws1]; [ constructor | ]. cbn. constructor.
  - split; split; cbn [fst snd]; [ reflexivity | | reflexivity | ].
    + intros x Hx. exact (Hg g1 x (or_introl eq_refl) Hx).
    + apply Hw. left. reflexivity.
  - apply IH; [ intros g x H; apply Hg; right; exact H | ].
    intros x Hx. apply Hw. right. exact Hx.
Qed.

Lemma step_non_tupled_witnesses (r : list (node * node)) (a1 a a1' a' : acc)
    (id : code_id) (arity : arity) (ps1 ps rs1 rs : list node)
    (x1 x : node) (ws1 ws : list node) :
  sim r a1 a -> nodes_rel r (acc_next a1) ps1 ps ->
  nodes_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  create_unknown_arity_non_tupled_call_witnesses id arity ps1 rs1 x1 a1
  = (ws1, a1') ->
  create_unknown_arity_non_tupled_call_witnesses id arity ps rs x a
  = (ws, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ nodes_rel r' (acc_next a1') ws1 ws.
Proof.
  intros Hs [Rp Bp] Hr Hx E1 E.
  unfold create_unknown_arity_non_tupled_call_witnesses in E1, E.
  rewrite <- Rp, groups_map in E. rewrite length_map in E.
  set (gs1 := at_least_one_group (group_by_parameter arity ps1)) in *.
  destruct (fresh_list (length gs1) a1) as [vs1 b1] eqn:G1.
  destruct (fresh_list (length gs1) a) as [vs b] eqn:G0.
  injection E1 as <- <-. injection E as <- <-.
  destruct (step_fresh_list sol AP X1 X (length gs1) r a1 a b1 b vs1 vs Hs G1
              G0)
    as (r1 & (Hs1 & He1 & Hk1) & Hv & Hbv).
  assert (Rgs : map (map (renamed r1)) gs1 = map (map (renamed r)) gs1).
  { apply map_ext_in. intros g Hg. apply map_ext_in. intros y Hy.
    apply He1. apply Bp. exact (groups_in arity ps1 g y Hg Hy). }
  destruct (step_witness_deps id rs1 rs x1 x (combine gs1 vs1)
              (combine (map (map (renamed r)) gs1) vs) r1 b1 b Hs1)
    as (r2 & (Hs2 & He2 & Hk2)).
  - rewrite <- Hv, <- Rgs. apply forall2_pw_rel; [ | exact Hbv ].
    intros g y Hg Hy. apply (below_mono (acc_next a1)); [ exact Hk1 | ].
    apply Bp. exact (groups_in arity ps1 g y Hg Hy).
  - exact (nodes_rel_ext _ _ _ _ _ _ He1 Hk1 Hr).
  - exact (node_rel_ext _ _ _ _ _ _ He1 Hk1 Hx).
  - exists r2. split; [ split; [ exact Hs2 | split; [ | lia ] ] | ].
    + exact (ext_trans _ _ _ _ _ Hk1 He1 He2).
    + exact (nodes_rel_ext _ _ _ _ _ _ He2 Hk2 (conj Hv Hbv)).
Qed.

Lemma step_unknown_witnesses (r : list (node * node)) (a1 a a1' a' : acc)
    (id : code_id) (tupled : bool) (arity : arity) (ps1 ps rs1 rs : list node)
    (x1 x : node) (ws1 ws : list node) :
  sim r a1 a -> nodes_rel r (acc_next a1) ps1 ps ->
  nodes_rel r (acc_next a1) rs1 rs -> node_rel r (acc_next a1) x1 x ->
  create_unknown_arity_call_witnesses id tupled arity ps1 rs1 x1 a1
  = (ws1, a1') ->
  create_unknown_arity_call_witnesses id tupled arity ps rs x a = (ws, a') ->
  ∃ r', stepped r a1 r' a1' a' ∧ nodes_rel r' (acc_next a1') ws1 ws.
Proof.
  unfold create_unknown_arity_call_witnesses. destruct tupled.
  - apply step_tupled_witnesses.
  - apply step_non_tupled_witnesses.
Qed.

(* Both runs prepare the same code. *)
Lemma step_prepare_code (r : list (node * node)) (a1 a : acc)
    (id : code_id) (c : code) :
  sim r a1 a ->
  ∃ r' b1 b cd1,
    prepare_code id c a1 = add_code_dep id cd1 b1
    ∧ prepare_code id c a = add_code_dep id (rename_cd r' cd1) b
    ∧ stepped r a1 r' b1 b ∧ all_below (acc_next b1) (cd_nodes cd1).
Proof.
  intros Hs. unfold prepare_code.
  destruct (fresh_list (length (code_result_kinds c)) a1) as [rs1 b1] eqn:G1,
    (fresh_list (length (code_result_kinds c)) a) as [rs b] eqn:G0.
  destruct (step_fresh_list sol AP X1 X _ r a1 a b1 b rs1 rs Hs G1 G0)
    as (r1 & S1 & Hrs & Hbrs).
  destruct (fresh b1) as [x1 c1] eqn:F1, (fresh b) as [x c0] eqn:F0.
  destruct (step_fresh sol AP X1 X r1 b1 b c1 c0 x1 x (proj1 S1) F1 F0)
    as (r2 & S2 & Hx & Hbx).
  destruct (fresh c1) as [m1 d1] eqn:H1, (fresh c0) as [m d] eqn:H0.
  destruct (step_fresh sol AP X1 X r2 c1 c0 d1 d m1 m (proj1 S2) H1 H0)
    as (r3 & S3 & Hm & Hbm).
  destruct (fresh_list (length (code_params_kinds c)) d1) as [ps1 e1] eqn:J1,
    (fresh_list (length (code_params_kinds c)) d) as [ps e] eqn:J0.
  destruct (step_fresh_list sol AP X1 X _ r3 d1 d e1 e ps1 ps (proj1 S3) J1 J0)
    as (r4 & S4 & Hps & Hbps).
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S1 S2) as S12.
  pose proof (stepped_trans _ _ _ _ _ _ _ _ _ _ _ _ S12 S3) as S13.
  destruct S2 as (_ & He2 & Hk2). destruct S3 as (_ & He3 & Hk3).
  destruct S4 as (Hs4 & He4 & Hk4).
  destruct S1 as (_ & He1 & Hk1).
  assert (Nrs : nodes_rel r4 (acc_next e1) rs1 rs).
  { apply (nodes_rel_ext r1 r4 (acc_next b1)); [ | lia | split; auto ].
    exact (ext_trans r1 r3 r4 (acc_next b1) (acc_next d1) ltac:(lia)
             (ext_trans _ _ _ _ _ Hk2 He2 He3) He4). }
  assert (Nx : node_rel r4 (acc_next e1) x1 x).
  { apply (node_rel_ext r2 r4 (acc_next c1)); [ | lia | split; auto ].
    exact (ext_trans _ _ _ _ _ Hk3 He3 He4). }
  assert (Nm : node_rel r4 (acc_next e1) m1 m).
  { apply (node_rel_ext r3 r4 (acc_next d1)); [ exact He4 | lia
                                              | split; auto ]. }
  destruct (create_known_arity_call_witness id ps1 rs1 x1 e1) as [k1 f1]
    eqn:K1.
  destruct (create_known_arity_call_witness id ps rs x e) as [k f] eqn:K0.
  destruct (step_known_witness r4 e1 e f1 f id ps1 ps rs1 rs x1 x k1 k Hs4
              (conj Hps Hbps) Nrs Nx K1 K0) as (r5 & (Hs5 & He5 & Hk5) & Nk).
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps1 rs1 x1 f1) as [us1 g1] eqn:U1.
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x f) as [us g] eqn:U0.
  destruct (step_unknown_witnesses r5 f1 f g1 g id (code_is_tupled c)
              (code_params_arity c) ps1 ps rs1 rs x1 x us1 us Hs5
              (nodes_rel_ext _ _ _ _ _ _ He5 Hk5 (conj Hps Hbps))
              (nodes_rel_ext _ _ _ _ _ _ He5 Hk5 Nrs)
              (node_rel_ext _ _ _ _ _ _ He5 Hk5 Nx) U1 U0)
    as (r6 & (Hs6 & He6 & Hk6) & Nus).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs6) as Hkeys.
  set (cd1 := {| cd_params := ps1; cd_my_closure := m1; cd_return := rs1;
                 cd_exn := x1; cd_known_arity_call_witness := k1;
                 cd_unknown_arity_call_witnesses := us1 |}).
  exists r6, (add_fact (Fact_any_source (Node_code_id id)) g1),
    (add_fact (Fact_any_source (Node_code_id id)) g), cd1.
  assert (He46 : ext r4 r6 (acc_next e1)) by
    exact (ext_trans _ _ _ _ _ Hk5 He5 He6).
  split; [ reflexivity | split; [ | split ] ].
  - unfold cd1, rename_cd. cbn [cd_params cd_my_closure cd_return cd_exn
      cd_known_arity_call_witness cd_unknown_arity_call_witnesses].
    destruct (nodes_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) (conj Hps Hbps))
      as [-> _].
    destruct (nodes_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nrs) as [-> _].
    destruct (node_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nx) as [-> _].
    destruct (node_rel_ext _ _ _ _ _ _ He46 (Pos.le_refl _) Nm) as [-> _].
    destruct (node_rel_ext _ _ _ _ _ _ He6 Hk6 Nk) as [-> _].
    destruct Nus as [-> _]. reflexivity.
  - split; [ | split ].
    + apply sim_add_in; [ exact Hs6 | ]. intros g0 [<- | []].
      split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_code_id' by exact Hkeys; reflexivity | ].
      intros n Hn. cbn in Hn. destruct Hn as [<- | []]. exact I.
    + exact (ext_trans _ _ _ _ _ (proj2 (proj2 S13)) (proj1 (proj2 S13))
               (ext_trans _ _ _ _ _ Hk4 He4 He46)).
    + cbn. lia.
  - cbn [acc_next add_fact add_facts]. unfold cd_nodes, cd1.
    cbn [cd_params cd_my_closure cd_return cd_exn
         cd_known_arity_call_witness cd_unknown_arity_call_witnesses].
    apply all_below_app. split; [ | apply all_below_cons; split;
      [ | apply all_below_app; split; [ | apply all_below_cons; split;
        [ | apply all_below_cons; split ] ] ] ].
    + apply (all_below_mono (acc_next e1)); [ lia | exact Hbps ].
    + apply (below_mono (acc_next d1)); [ lia | exact Hbm ].
    + apply (all_below_mono (acc_next b1)); [ lia | exact Hbrs ].
    + apply (below_mono (acc_next c1)); [ lia | exact Hbx ].
    + apply (below_mono (acc_next f1)); [ lia | exact (proj2 Nk) ].
    + exact (proj2 Nus).
Qed.

End Prepare.

(* What the preparation of code keeps: the apply deps and the closure
   deps; the code deps but the one added. *)
Definition keeps (a a' : acc) : Prop :=
  grows a a' ∧ acc_apply_deps a' = acc_apply_deps a
  ∧ acc_closure_deps a' = acc_closure_deps a.

Lemma keeps_refl (a : acc) : keeps a a.
Proof. split; [ apply grows_refl | split; reflexivity ]. Qed.

Lemma keeps_trans (a a1 a2 : acc) : keeps a a1 -> keeps a1 a2 -> keeps a a2.
Proof.
  intros (G1 & A1 & C1) (G2 & A2 & C2).
  split; [ exact (grows_trans _ _ _ G1 G2) | split; congruence ].
Qed.

Lemma keeps_fresh (a : acc) : keeps a (snd (fresh a)).
Proof. split; [ apply grows_fresh | split; reflexivity ]. Qed.

Lemma keeps_add (L : list fact) (a : acc) : keeps a (add_facts L a).
Proof. split; [ apply grows_add | split; reflexivity ]. Qed.

Lemma keeps_fresh_list (n : nat) (a : acc) : keeps a (snd (fresh_list n a)).
Proof.
  revert a. induction n as [ | n IH]; intros a; [ apply keeps_refl | ].
  cbn [fresh_list]. destruct (fresh a) as [x a0] eqn:Ef.
  destruct (fresh_list n a0) as [xs a'] eqn:E. cbn [snd].
  eapply keeps_trans; [ | specialize (IH a0); rewrite E in IH; exact IH ].
  pose proof (keeps_fresh a) as G. rewrite Ef in G. exact G.
Qed.

Ltac keeps_fresh b :=
  let x := fresh "x" in let b' := fresh "b" in let E := fresh "E" in
  destruct (FlambdaReaperTraversal.fresh b) as [x b'] eqn:E;
  eapply keeps_trans;
    [ let G := fresh "G" in
      pose proof (keeps_fresh b) as G; rewrite E in G; exact G | ].

Lemma keeps_known_witness (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  keeps a (snd (create_known_arity_call_witness id ps rs x a)).
Proof.
  unfold create_known_arity_call_witness. keeps_fresh a. apply keeps_add.
Qed.

Lemma keeps_witness_deps (id : code_id) (rs : list node) (x : node) :
  ∀ pw a, keeps a (unknown_arity_witness_deps id rs x pw a).
Proof.
  induction pw as [ | [f w] rest IH]; intros a; [ apply keeps_refl | ].
  cbn [unknown_arity_witness_deps].
  destruct rest as [ | [f' nw] rest'].
  - eapply keeps_trans; apply keeps_add.
  - match goal with
    | |- keeps _ (let '(_, _) := fresh (add_facts ?L ?a0) in _) =>
      apply (keeps_trans a0 (add_facts L a0)); [ apply keeps_add | ];
      keeps_fresh (add_facts L a0)
    end.
    eapply keeps_trans; [ apply keeps_add | apply IH ].
Qed.

Lemma keeps_unknown_witnesses (id : code_id) (t : bool) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  keeps a (snd (create_unknown_arity_call_witnesses id t ar ps rs x a)).
Proof.
  unfold create_unknown_arity_call_witnesses. destruct t.
  - unfold create_unknown_arity_tupled_call_witnesses.
    keeps_fresh a. keeps_fresh b. keeps_fresh b0. apply keeps_add.
  - unfold create_unknown_arity_non_tupled_call_witnesses.
    destruct (fresh_list _ a) as [ws b] eqn:E. cbn [snd].
    eapply keeps_trans; [ | apply keeps_witness_deps ].
    match type of E with
    | fresh_list ?n _ = _ =>
      pose proof (keeps_fresh_list n a) as G; rewrite E in G; exact G
    end.
Qed.

Lemma prepare_code_keeps (id : code_id) (c : code) (a : acc) :
  ∃ cd b, prepare_code id c a = add_code_dep id cd b ∧ keeps a b.
Proof.
  unfold prepare_code.
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs b1] eqn:E1.
  destruct (fresh b1) as [x b2] eqn:E2.
  destruct (fresh b2) as [m b3] eqn:E3.
  destruct (fresh_list (length (code_params_kinds c)) b3) as [ps b4] eqn:E4.
  destruct (create_known_arity_call_witness id ps rs x b4) as [k b5] eqn:E5.
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x b5) as [us b6] eqn:E6.
  eexists _, _. split; [ reflexivity | ].
  pose proof (keeps_fresh_list (length (code_result_kinds c)) a) as G1.
  rewrite E1 in G1.
  pose proof (keeps_fresh b1) as G2. rewrite E2 in G2.
  pose proof (keeps_fresh b2) as G3. rewrite E3 in G3.
  pose proof (keeps_fresh_list (length (code_params_kinds c)) b3) as G4.
  rewrite E4 in G4.
  pose proof (keeps_known_witness id ps rs x b4) as G5. rewrite E5 in G5.
  pose proof (keeps_unknown_witnesses id (code_is_tupled c)
                (code_params_arity c) ps rs x b5) as G6.
  rewrite E6 in G6.
  repeat (eapply keeps_trans; [ eassumption | ]). apply keeps_add.
Qed.

Lemma prepare_code_cds (id : code_id) (c : code) (a : acc) :
  ∃ cd, acc_code_deps (prepare_code id c a) = (id, cd) :: acc_code_deps a.
Proof.
  destruct (prepare_code_keeps id c a) as (cd & b & -> & (G & _)).
  exists cd. cbn. destruct G as (_ & _ & _ & _ & -> & _). reflexivity.
Qed.

(* The code deps that the preparation of bindings adds. *)
Lemma prepare_fold_lookup_none (id : code_id) :
  ∀ (bs : list static_binding) (a : acc),
    lookup id (acc_code_deps
                 (List.fold_left (fun a b => prepare_binding b a) bs a))
    = None ->
    (∀ c, Bind_code id c ∉ bs) ∧ lookup id (acc_code_deps a) = None.
Proof.
  induction bs as [ | b bs IH]; intros a H; [ split; [ intros c [] | ] | ].
  - exact H.
  - cbn [List.fold_left] in H. destruct (IH _ H) as [Hn Hl].
    destruct b as [id' c' | id' | s const]; cbn [prepare_binding] in Hl.
    + destruct (prepare_code_cds id' c' a) as (cd & Ec). rewrite Ec in Hl.
      rewrite lookup_cons in Hl. destruct (Pos.eqb id id') eqn:E;
        [ discriminate Hl | ].
      split; [ | exact Hl ].
      intros c [Heq | Hin]; [ | exact (Hn c Hin) ].
      injection Heq as -> _. rewrite Pos.eqb_refl in E. discriminate E.
    + split; [ | exact Hl ]. intros c [Heq | Hin];
        [ discriminate Heq | exact (Hn c Hin) ].
    + split; [ | exact Hl ]. intros c [Heq | Hin];
        [ discriminate Heq | exact (Hn c Hin) ].
Qed.

Lemma prepare_fold_lookup_other (id : code_id) :
  ∀ (bs : list static_binding) (a : acc),
    (∀ c, Bind_code id c ∉ bs) ->
    lookup id (acc_code_deps
                 (List.fold_left (fun a b => prepare_binding b a) bs a))
    = lookup id (acc_code_deps a).
Proof.
  induction bs as [ | b bs IH]; intros a H; [ reflexivity | ].
  cbn [List.fold_left]. rewrite IH by (intros c Hc; apply (H c); right;
                                       exact Hc).
  destruct b as [id' c' | id' | s const]; cbn [prepare_binding];
    try reflexivity.
  destruct (prepare_code_cds id' c' a) as (cd & ->).
  rewrite lookup_cons. destruct (Pos.eqb id id') eqn:E; [ | reflexivity ].
  apply Pos.eqb_eq in E. subst id'. exfalso. apply (H c'). left. reflexivity.
Qed.

Lemma prepare_fold_lookup_some (id : code_id) (c : code) :
  ∀ (bs : list static_binding) (a : acc),
    Bind_code id c ∈ bs ->
    lookup id (acc_code_deps
                 (List.fold_left (fun a b => prepare_binding b a) bs a))
    <> None.
Proof.
  intros bs a Hin H. apply prepare_fold_lookup_none in H as [H _].
  exact (H c Hin).
Qed.

Lemma subrel_nil_l {A B : Type} (R : A -> B -> Prop) (l : list B) :
  subrel R [] l.
Proof. induction l; constructor; assumption. Qed.

Lemma stepped_compose (sol : solution) (AP : node -> Prop)
    (X1 X Y1 Y : finite_map code_dep)
    (r r1 r2 : list (node * node)) (a1 b1 b c1 c : acc) :
  stepped sol AP X1 X r a1 r1 b1 b -> stepped sol AP Y1 Y r1 b1 r2 c1 c ->
  stepped sol AP Y1 Y r a1 r2 c1 c.
Proof.
  intros (_ & He1 & Hk1) (Hs2 & He2 & Hk2).
  split; [ exact Hs2 | split; [ exact (ext_trans _ _ _ _ _ Hk1 He1 He2)
                              | lia ] ].
Qed.

(* With no apply dep and no closure dep in the run of the first rebuilt
   unit, the relation does not read the code deps. *)
Lemma sim_cds_any (sol : solution) (AP : node -> Prop)
    (X1 X Y1 Y : finite_map code_dep) (r : list (node * node)) (a1 a : acc) :
  sim sol AP X1 X r a1 a -> acc_apply_deps a1 = [] ->
  acc_closure_deps a1 = [] ->
  acc_code_deps a1 = Y1 -> acc_code_deps a = Y -> sim sol AP Y1 Y r a1 a.
Proof.
  intros Hs Ha Hc H1 H. constructor.
  - exact (sim_facts _ _ _ _ _ _ _ Hs).
  - exact (sim_low _ _ _ _ _ _ _ Hs).
  - intros d Hd. rewrite Ha in Hd. destruct Hd.
  - rewrite Hc. apply subrel_nil_l.
  - exact (sim_syms _ _ _ _ _ _ _ Hs).
  - exact (sim_keys _ _ _ _ _ _ _ Hs).
  - exact (sim_vals _ _ _ _ _ _ _ Hs).
  - exact H1.
  - exact H.
Qed.

Lemma sim_add_code_dep (sol : solution) (AP : node -> Prop)
    (X1 X : finite_map code_dep) (r : list (node * node)) (a1 a : acc)
    (id : code_id) (cd1 cd : code_dep) :
  sim sol AP X1 X r a1 a -> acc_apply_deps a1 = [] ->
  acc_closure_deps a1 = [] ->
  sim sol AP ((id, cd1) :: acc_code_deps a1) ((id, cd) :: acc_code_deps a) r
    (add_code_dep id cd1 a1) (add_code_dep id cd a).
Proof.
  intros Hs Ha Hc. constructor; cbn.
  - exact (sim_facts _ _ _ _ _ _ _ Hs).
  - exact (sim_low _ _ _ _ _ _ _ Hs).
  - intros d Hd. rewrite Ha in Hd. destruct Hd.
  - rewrite Hc. apply subrel_nil_l.
  - exact (sim_syms _ _ _ _ _ _ _ Hs).
  - exact (sim_keys _ _ _ _ _ _ _ Hs).
  - exact (sim_vals _ _ _ _ _ _ _ Hs).
  - reflexivity.
  - reflexivity.
Qed.

Lemma sim_add_code_dep_unit (sol : solution) (AP : node -> Prop)
    (X1 X : finite_map code_dep) (r : list (node * node)) (a1 a : acc)
    (id : code_id) (cd : code_dep) :
  sim sol AP X1 X r a1 a -> acc_apply_deps a1 = [] ->
  acc_closure_deps a1 = [] ->
  sim sol AP (acc_code_deps a1) ((id, cd) :: acc_code_deps a) r a1
    (add_code_dep id cd a).
Proof.
  intros Hs Ha Hc. constructor; cbn.
  - exact (sim_facts _ _ _ _ _ _ _ Hs).
  - exact (sim_low _ _ _ _ _ _ _ Hs).
  - intros d Hd. rewrite Ha in Hd. destruct Hd.
  - rewrite Hc. apply subrel_nil_l.
  - exact (sim_syms _ _ _ _ _ _ _ Hs).
  - exact (sim_keys _ _ _ _ _ _ _ Hs).
  - exact (sim_vals _ _ _ _ _ _ _ Hs).
  - reflexivity.
  - reflexivity.
Qed.

(* The code deps of the two runs, related by the renaming. *)
Definition cds_rel (r : list (node * node)) (k : positive)
    (cds1 cds : finite_map code_dep) : Prop :=
  ∀ id cd1, lookup id cds1 = Some cd1 ->
    lookup id cds = Some (rename_cd r cd1) ∧ all_below k (cd_nodes cd1).

Lemma cds_rel_ext (r r' : list (node * node)) (k k' : positive)
    (cds1 cds : finite_map code_dep) :
  ext r r' k -> (k <= k')%positive -> cds_rel r k cds1 cds ->
  cds_rel r' k' cds1 cds.
Proof.
  intros He Hk H id cd1 L. destruct (H id cd1 L) as [L' B].
  split; [ rewrite (rename_cd_ext r r' k cd1 He B); exact L'
         | exact (all_below_mono _ _ _ Hk B) ].
Qed.

Section Unit.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable ucids : list code_id.
Variable ff : positive.
Variable AP : node -> Prop.

(* The binding of the first rebuild at the place of a binding of code. *)
Definition rbind (b : static_binding) : static_binding :=
  match b with
  | Bind_code id c =>
    if is_code_id_used sol id
    then Bind_code id (rebuild_code F sol pdc ucids ff None id c)
    else Bind_deleted_code id
  | Bind_deleted_code _ | Bind_symbol _ _ => b
  end.

Lemma rebuild_bindings_plain (en : rebuild_env) (bs : list static_binding) :
  forallb plain_binding bs = true ->
  flat_map (rebuild_binding F sol pdc ucids ff None en) bs = map rbind bs.
Proof.
  induction bs as [ | b bs IH]; [ reflexivity | ]. cbn [forallb].
  intros H. apply andb_true_iff in H as [H1 H2].
  cbn [flat_map map]. rewrite IH by exact H2.
  destruct b as [id c | id | s const]; cbn in H1; try discriminate H1;
    cbn [rebuild_binding rbind]; [ destruct (is_code_id_used sol id) | ];
    reflexivity.
Qed.

Lemma prepare_code_rebuild (id : code_id) (c : code) (a : acc) :
  prepare_code id (rebuild_code F sol pdc ucids ff None id c) a
  = prepare_code id c a.
Proof. destruct c. reflexivity. Qed.

Lemma step_prepare_bindings (bs : list static_binding) :
  ∀ (r : list (node * node)) (a1 a : acc),
    sim sol AP (acc_code_deps a1) (acc_code_deps a) r a1 a ->
    acc_apply_deps a1 = [] -> acc_closure_deps a1 = [] ->
    cds_rel r (acc_next a1) (acc_code_deps a1) (acc_code_deps a) ->
    (∀ id, lookup id (acc_code_deps a) = None ->
       lookup id (acc_code_deps a1) = None) ->
    forallb plain_binding bs = true ->
    NoDup (flat_map code_ids_bound bs) ->
    (∀ id, id ∈ flat_map code_ids_bound bs ->
       lookup id (acc_code_deps a) = None) ->
    ∃ r',
      stepped sol AP
        (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                          (map rbind bs) a1))
        (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                          bs a))
        r a1 r'
        (List.fold_left (fun a b => prepare_binding b a) (map rbind bs) a1)
        (List.fold_left (fun a b => prepare_binding b a) bs a)
      ∧ acc_apply_deps (List.fold_left (fun a b => prepare_binding b a)
                          (map rbind bs) a1) = []
      ∧ acc_closure_deps (List.fold_left (fun a b => prepare_binding b a)
                            (map rbind bs) a1) = []
      ∧ cds_rel r'
          (acc_next (List.fold_left (fun a b => prepare_binding b a)
                       (map rbind bs) a1))
          (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                            (map rbind bs) a1))
          (acc_code_deps (List.fold_left (fun a b => prepare_binding b a)
                            bs a)).
Proof.
  induction bs as [ | b bs IH];
    intros r a1 a Hs Ha Hc Hcds Hdom Hpl Hnd Hfresh.
  - exists r. split; [ apply stepped_refl; exact Hs | auto ].
  - cbn [forallb] in Hpl. apply andb_true_iff in Hpl as [Hb Hpl].
    cbn [flat_map] in Hnd, Hfresh.
    pose proof (NoDup_app_remove_l _ _ Hnd) as Hnd'.
    assert (Hfresh' : ∀ id, id ∈ flat_map code_ids_bound bs ->
                       lookup id (acc_code_deps a) = None)
      by (intros id Hid; apply Hfresh, in_or_app; right; exact Hid).
    cbn [map List.fold_left].
    destruct b as [id c | id | s const]; cbn in Hb; try discriminate Hb.
    + assert (Hid : lookup id (acc_code_deps a) = None)
        by (apply Hfresh; left; reflexivity).
      assert (Hnot : ∀ id', id' ∈ flat_map code_ids_bound bs -> id' <> id).
      { intros id' Hid' ->. cbn [code_ids_bound app] in Hnd.
        apply NoDup_cons_iff in Hnd as [Hn _]. exact (Hn Hid'). }
      cbn [rbind]. destruct (is_code_id_used sol id) eqn:Eu;
        cbn [prepare_binding].
      * rewrite prepare_code_rebuild.
        destruct (step_prepare_code sol AP (acc_code_deps a1) (acc_code_deps a)
                    r a1 a id c Hs)
          as (r1 & b1 & b & cd1 & E1 & E0 & (Hs1 & He1 & Hk1) & Hbcd).
        destruct (prepare_code_keeps id c a1) as (cd1' & b1' & E1' & K1).
        rewrite E1 in E1'. destruct K1 as (_ & Ka1 & Kc1).
        pose proof (f_equal acc_apply_deps E1') as Ea1.
        pose proof (f_equal acc_closure_deps E1') as Ec1. cbn in Ea1, Ec1.
        rewrite E1, E0.
        assert (Ha1 : acc_apply_deps b1 = []) by congruence.
        assert (Hc1 : acc_closure_deps b1 = []) by congruence.
        pose proof (sim_cds1 _ _ _ _ _ _ _ Hs1) as Ecd1.
        pose proof (sim_cds _ _ _ _ _ _ _ Hs1) as Ecd.
        pose proof (sim_add_code_dep sol AP _ _ r1 b1 b id cd1
                      (rename_cd r1 cd1)
                      Hs1 Ha1 Hc1) as Hs2.
        destruct (IH r1 (add_code_dep id cd1 b1)
                    (add_code_dep id (rename_cd r1 cd1) b) Hs2 Ha1 Hc1)
          as (r2 & S2 & R2).
        -- intros id' cd' L. cbn [acc_code_deps add_code_dep] in L |- *.
           rewrite lookup_cons in L |- *.
           destruct (Pos.eqb id' id).
           ++ injection L as <-. split; [ reflexivity | exact Hbcd ].
           ++ rewrite Ecd1 in L. rewrite Ecd.
              exact (cds_rel_ext _ _ _ _ _ _ He1 Hk1 Hcds id' cd' L).
        -- intros id' L. cbn [acc_code_deps add_code_dep] in L |- *.
           rewrite lookup_cons in L |- *.
           destruct (Pos.eqb id' id); [ discriminate L | ].
           rewrite Ecd1. rewrite Ecd in L. exact (Hdom id' L).
        -- exact Hpl.
        -- exact Hnd'.
        -- intros id' Hid'. cbn [acc_code_deps add_code_dep].
           rewrite lookup_cons.
           destruct (Pos.eqb id' id) eqn:E;
             [ apply Pos.eqb_eq in E; exfalso; exact (Hnot id' Hid' E) | ].
           rewrite Ecd. exact (Hfresh' id' Hid').
        -- exists r2. split; [ | exact R2 ].
           refine (stepped_compose _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ S2).
           split; [ exact Hs2 | split; [ exact He1 | cbn; exact Hk1 ] ].
      * destruct (prepare_code_keeps id c a) as (cd & b & -> & (G & _ & _)).
        pose proof G as (_ & _ & _ & _ & Gcd & _).
        assert (Hs1 : sim sol AP (acc_code_deps a1)
                        (acc_code_deps (add_code_dep id cd b)) r a1
                        (add_code_dep id cd b)).
        { apply (sim_add_code_dep_unit sol AP (acc_code_deps a1)
                   (acc_code_deps a)); [ | exact Ha | exact Hc ].
          eapply sim_cds_any; [ eapply sim_grow; [ exact Hs | exact G ]
                              | exact Ha | exact Hc | reflexivity | ].
          exact Gcd. }
        assert (Hid1 : lookup id (acc_code_deps a1) = None)
          by exact (Hdom id Hid).
        destruct (IH r a1 (add_code_dep id cd b) Hs1 Ha Hc) as (r2 & S2 & R2).
        -- intros id' cd' L. cbn [acc_code_deps add_code_dep].
           rewrite lookup_cons.
           destruct (Pos.eqb id' id) eqn:E;
             [ apply Pos.eqb_eq in E; subst id'; congruence | ].
           rewrite Gcd. exact (Hcds id' cd' L).
        -- intros id' L. cbn [acc_code_deps add_code_dep] in L.
           rewrite lookup_cons in L.
           destruct (Pos.eqb id' id); [ discriminate L | ].
           rewrite Gcd in L. exact (Hdom id' L).
        -- exact Hpl.
        -- exact Hnd'.
        -- intros id' Hid'. cbn [acc_code_deps add_code_dep].
           rewrite lookup_cons.
           destruct (Pos.eqb id' id) eqn:E;
             [ apply Pos.eqb_eq in E; exfalso; exact (Hnot id' Hid' E) | ].
           rewrite Gcd. exact (Hfresh' id' Hid').
        -- exists r2. split; [ exact S2 | exact R2 ].
    + cbn [rbind prepare_binding].
      exact (IH r a1 a Hs Ha Hc Hcds Hdom Hpl Hnd' Hfresh').
Qed.

End Unit.

(* ======================================================================== *)
(* The code                                                                 *)
(* ======================================================================== *)

Lemma in_combine_map_r' {A B C : Type} (f : B -> C) (l1 : list A)
    (l2 : list B) (x : A) (z : B) :
  (x, z) ∈ combine l1 l2 -> (x, f z) ∈ combine l1 (map f l2).
Proof.
  revert l2. induction l1 as [ | a l1 IH]; intros l2 H; [ destruct H | ].
  destruct l2 as [ | b l2]; [ destruct H | ]. cbn in H |- *.
  destruct H as [H | H]; [ injection H as <- <-; left; reflexivity | ].
  right. exact (IH l2 H).
Qed.

Lemma grows_traverse_code (env : traverse_env) (id : code_id) (c : code)
    (a : acc) :
  plain_expr (code_body c) = true -> grows a (traverse_code env id c a).
Proof.
  destruct c as [params mc ret exn md body]. cbn [code_body traverse_code].
  intros H. destruct (lookup id (acc_code_deps a)); [ | apply grows_refl ].
  eapply grows_trans; [ apply grows_add | ].
  exact (proj1 grows_traverse body H _ _).
Qed.

Section Bindings.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
Variable ucids : list code_id.
Variable prepared : list code_id.
Variable ff : positive.
Variables cds1 cds : finite_map code_dep.
Variable Lfin : list fact.
Variable AP : node -> Prop.
Variable args_cond : apply_expr -> bool.

Hypothesis Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
  s_has_usage sol x = true -> s_has_usage sol s = true.
Hypothesis Hcode : ∀ id, apply_code_ok sol prepared id = true ->
  code_ok cds1 cds id.
Hypothesis Hargs : ∀ en ap, args_cond ap = true ->
  Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap).

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

(* The two environments of the traversal, related as the class needs
   them. *)
Definition envs_ok (env1 env : traverse_env) : Prop :=
  env_should_preserve_direct_calls env1 = env_should_preserve_direct_calls env
  ∧ env_should_preserve_direct_calls env = pres
  ∧ incl (env_value_slots_to_keep env1) (env_value_slots_to_keep env)
  ∧ env_unit_code_ids env1 = env_unit_code_ids env
  ∧ env_unit_code_ids env = ucids.

Lemma step_traverse_code (env1 env : traverse_env) (r : list (node * node))
    (a1 a : acc) (id : code_id) (c : code) :
  plain_expr (code_body c) = true ->
  plain_rebuild_expr F sol pdc pres ucids prepared [] (code_body c) = true ->
  sim r a1 a -> cds_rel r (acc_next a1) cds1 cds -> lookup id cds1 <> None ->
  envs_ok env1 env ->
  incl (acc_facts (traverse_code env id c a)) Lfin ->
  calls_ok args_cond (code_body c) = true ->
  ∃ r', stepped r a1 r'
          (traverse_code env1 id (rebuild_code F sol pdc ucids ff None id c) a1)
          (traverse_code env id c a).
Proof.
  intros Hpl Hpr Hs Hcds Hid (Ep & Ep' & Es & Eu & Eu') Hinc Hco.
  destruct c as [params mc ret exn md body].
  cbn [code_body rebuild_code traverse_code] in Hpl, Hpr, Hinc, Hco |- *.
  rewrite (sim_cds1 _ _ _ _ _ _ _ Hs), (sim_cds _ _ _ _ _ _ _ Hs) in *.
  destruct (lookup id cds1) as [cd1 | ] eqn:L1; [ | contradiction ].
  destruct (Hcds id cd1 L1) as [L0 Bcd]. rewrite L0 in Hinc |- *.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
  set (b1 := add_facts _ a1). set (b := add_facts _ a) in Hinc |- *.
  assert (Hs1 : sim r b1 b).
  { apply sim_add_in; [ exact Hs | ]. intros g [<- | Hg].
    - split.
      + left. cbn [rename_fact map_fact].
        rewrite renamed_variable' by exact Hkeys. reflexivity.
      + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
          [ exact I | ].
        apply Bcd. unfold cd_nodes. apply in_or_app. right. left.
        reflexivity.
    - apply in_map_iff in Hg as ([p arg] & <- & Hin). split.
      + right. apply in_map_iff. exists (p, renamed r arg).
        cbn [rename_fact map_fact].
        rewrite renamed_variable' by exact Hkeys.
        split; [ reflexivity | ].
        exact (in_combine_map_r' (renamed r) _ _ p arg Hin).
      + intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
          [ exact I | ].
        apply Bcd. unfold cd_nodes. apply in_or_app. left.
        exact (in_combine_r _ _ _ _ Hin). }
  destruct (existsb _ _).
  - cbn [traverse]. exists r. apply stepped_same; [ | cbn; lia ].
    eapply sim_grow; [ exact Hs1 | ]. exact (proj1 grows_traverse body Hpl _ _).
  - destruct (proj1 (step_traverse F sol pdc pres ucids prepared ff cds1 cds
                       Lfin AP args_cond Hacc Hcode Hargs) body Hpl
                (bind_variables empty_env
                   ((mc, Value) :: with_kinds params
                                     (unarize (cm_params_arity md))))
                (code_env env1 id ret exn cd1)
                (code_env env id ret exn (rename_cd r cd1)) r b1 b eq_refl
                Hpr Hs1) as (r' & S).
    + constructor; cbn [code_env FlambdaReaperTraversal.env_conts
                        env_current_code_id env_should_preserve_direct_calls
                        env_value_slots_to_keep env_unit_code_ids].
      * intros c Hc. cbn [bind_variables bind_variables_then
                          FlambdaReaperRebuild.env_conts empty_env app].
        rewrite !lookup_cons.
        destruct (Pos.eqb c exn); [ | destruct (Pos.eqb c ret) ].
        -- cbn. split; [ reflexivity | ].
           intros n [<- | []]. apply Bcd. unfold cd_nodes.
           apply in_or_app. right. right. apply in_or_app. right. left.
           reflexivity.
        -- cbn. split; [ reflexivity | ].
           intros n Hn. apply Bcd. unfold cd_nodes.
           apply in_or_app. right. right. apply in_or_app. left. exact Hn.
        -- reflexivity.
      * reflexivity.
      * exact Ep.
      * exact Es.
      * exact Eu.
    + exact Ep'.
    + exact Eu'.
    + exact Hinc.
    + exact Hco.
    + exists r'. exact S.
Qed.


Lemma step_traverse_bindings (env1 env : traverse_env)
    (bs : list static_binding) :
  ∀ (r : list (node * node)) (a1 a : acc),
    sim r a1 a -> cds_rel r (acc_next a1) cds1 cds ->
    forallb plain_binding bs = true ->
    (∀ id c, Bind_code id c ∈ bs ->
       plain_rebuild_expr F sol pdc pres ucids prepared [] (code_body c)
       = true) ->
    (∀ id c, Bind_code id c ∈ bs -> is_code_id_used sol id = true ->
       lookup id cds1 <> None) ->
    (∀ id c, Bind_code id c ∈ bs -> calls_ok args_cond (code_body c) = true) ->
    envs_ok env1 env ->
    incl (acc_facts (List.fold_left (fun a b => traverse_binding env b a)
                       bs a)) Lfin ->
    ∃ r', stepped r a1 r'
            (List.fold_left (fun a b => traverse_binding env1 b a)
               (map (rbind F sol pdc ucids ff) bs) a1)
            (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  induction bs as [ | b bs IH];
    intros r a1 a Hs Hcds Hpl Hpr Hused Hcob Henv Hinc.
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
    assert (Hpr' : ∀ id c, Bind_code id c ∈ bs ->
              plain_rebuild_expr F sol pdc pres ucids prepared []
                (code_body c) = true)
      by (intros id c H; apply (Hpr id c); right; exact H).
    assert (Hused' : ∀ id c, Bind_code id c ∈ bs ->
              is_code_id_used sol id = true -> lookup id cds1 <> None)
      by (intros id c H; apply (Hused id c); right; exact H).
    assert (Hcob' : ∀ id c, Bind_code id c ∈ bs ->
              calls_ok args_cond (code_body c) = true)
      by (intros id c H; apply (Hcob id c); right; exact H).
    destruct b as [id c | id | s const]; cbn in Hb; try discriminate Hb.
    + cbn [rbind]. destruct (is_code_id_used sol id) eqn:Eu.
      * cbn [traverse_binding] in Hinc |- *.
        destruct (step_traverse_code env1 env r a1 a id c Hb
                    (Hpr id c (or_introl eq_refl)) Hs Hcds
                    (Hused id c (or_introl eq_refl) Eu) Henv)
          as (r1 & (Hs1 & He1 & Hk1)).
        { eapply incl_tran; [ apply grows_facts, Hrest | exact Hinc ]. }
        { exact (Hcob id c (or_introl eq_refl)). }
        destruct (IH r1 _ _ Hs1 (cds_rel_ext _ _ _ _ _ _ He1 Hk1 Hcds) Hpl
                    Hpr' Hused' Hcob' Henv Hinc) as (r2 & S2).
        exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
      * cbn [traverse_binding] in Hinc |- *.
        exact (IH r a1 _ (sim_grow _ _ _ _ _ _ _ _ Hs
                            (grows_traverse_code env id c a Hb))
                 Hcds Hpl Hpr' Hused' Hcob' Henv Hinc).
    + cbn [rbind traverse_binding] in Hinc |- *.
      exact (IH r a1 a Hs Hcds Hpl Hpr' Hused' Hcob' Henv Hinc).
Qed.

End Bindings.

(* ======================================================================== *)
(* The delayed deps                                                         *)
(* ======================================================================== *)

Lemma grows_add_closure_dep (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  grows a (add_closure_dep cds d a).
Proof.
  unfold add_closure_dep. destruct (lookup _ cds); [ apply grows_add | ].
  destruct (fresh a) as [w b] eqn:E. eapply grows_trans; [ | apply grows_add ].
  pose proof (grows_fresh a) as G. rewrite E in G. exact G.
Qed.

Lemma rename_alias_for_caller (r : list (node * node)) (caller : option code_id)
    (x y : node) :
  keys_made r ->
  rename_fact r (alias_for_caller caller x y)
  = alias_for_caller caller (renamed r x) (renamed r y).
Proof.
  intros Hk. destruct caller; cbn; rewrite ?renamed_code_id' by exact Hk;
    reflexivity.
Qed.

Lemma below_alias_for_caller (k : positive) (caller : option code_id)
    (x y : node) :
  below k x -> below k y ->
  all_below k (fact_nodes (alias_for_caller caller x y)).
Proof.
  intros Hx Hy n Hn. destruct caller; cbn in Hn;
    repeat match goal with
           | H : _ ∨ _ |- _ => destruct H as [H | H]
           | H : False |- _ => destruct H
           end; subst; first [ assumption | exact I ].
Qed.

Section Delayed.

Variable sol : solution.
Variable AP : node -> Prop.
Variables cds1 cds : finite_map code_dep.

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

Lemma cd_nodes_in (cd : code_dep) (k : positive) :
  all_below k (cd_nodes cd) ->
  below k (cd_my_closure cd) ∧ below k (cd_known_arity_call_witness cd)
  ∧ (∀ w, w ∈ cd_unknown_arity_call_witnesses cd -> below k w).
Proof.
  intros H. unfold cd_nodes in H.
  rewrite all_below_app, all_below_cons, all_below_app, !all_below_cons in H.
  destruct H as (_ & Hm & _ & _ & Hk & Hu). split; [ exact Hm | ].
  split; [ exact Hk | exact Hu ].
Qed.

Lemma step_apply_dep_facts (r : list (node * node)) (k : positive)
    (d1 : apply_dep) (g : fact) :
  keys_made r -> cds_rel r k cds1 cds -> all_below k (ad_nodes d1) ->
  code_ok cds1 cds (ad_apply_code_id d1) ->
  g ∈ apply_dep_facts cds1 d1 ->
  rename_fact r g ∈ apply_dep_facts cds (rename_ad r d1)
  ∧ all_below k (fact_nodes g).
Proof.
  intros Hk Hcds Hb Hok Hg. unfold apply_dep_facts in Hg |- *.
  cbn [rename_ad ad_apply_code_id ad_function_containing_apply_expr
       ad_apply_closure ad_apply_call_witness].
  assert (Bc : below k (ad_apply_closure d1)) by (apply Hb; left; reflexivity).
  assert (Bw : below k (ad_apply_call_witness d1))
    by (apply Hb; right; left; reflexivity).
  destruct (lookup (ad_apply_code_id d1) cds1) as [cd1 | ] eqn:L1.
  - destruct (Hcds _ _ L1) as [L0 B]. rewrite L0.
    destruct (cd_nodes_in cd1 k B) as (Bm & Bk & _).
    destruct Hg as [<- | [<- | []]]; (split;
      [ rewrite rename_alias_for_caller by exact Hk; cbn; auto
      | apply below_alias_for_caller; assumption ]).
  - rewrite (Hok L1).
    destruct (ad_function_containing_apply_expr d1) as [id | ];
      destruct Hg as [<- | [<- | []]]; (split;
        [ cbn [rename_fact map_fact];
          rewrite ?renamed_code_id' by exact Hk; cbn; auto
        | intros n Hn; cbn in Hn;
          repeat match goal with
                 | H : _ ∨ _ |- _ => destruct H as [H | H]
                 | H : False |- _ => destruct H
                 end; subst; first [ assumption | exact I ] ]).
Qed.

Lemma step_closure_dep (r0 : list (node * node)) (k0 : positive)
    (r : list (node * node)) (b1 b : acc) (d1 d : closure_dep) :
  sim r b1 b -> ext r0 r k0 -> (k0 <= acc_next b1)%positive ->
  cds_rel r (acc_next b1) cds1 cds -> cld_rel cds1 cds r0 k0 d1 d ->
  ∃ r', stepped r b1 r' (add_closure_dep cds1 d1 b1)
          (add_closure_dep cds d b).
Proof.
  intros Hs He Hk Hcds (Bc & Hok & <-).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
  assert (Rc : renamed r (cld_let_bound_name_of_the_closure d1)
               = renamed r0 (cld_let_bound_name_of_the_closure d1))
    by exact (He _ Bc).
  assert (Bc' : below (acc_next b1) (cld_let_bound_name_of_the_closure d1))
    by exact (below_mono _ _ _ Hk Bc).
  unfold add_closure_dep. cbn [rename_cld cld_let_bound_name_of_the_closure
                               cld_closure_code_id].
  set (c1 := cld_let_bound_name_of_the_closure d1) in *.
  set (id := cld_closure_code_id d1) in *.
  destruct (lookup id cds1) as [cd1 | ] eqn:L1.
  - destruct (Hcds _ _ L1) as [L0 B]. rewrite L0.
    destruct (cd_nodes_in cd1 _ B) as (Bm & Bk & Bu).
    exists r. apply stepped_same; [ | cbn; lia ].
    apply sim_add_in; [ exact Hs | ]. intros g Hg.
    destruct Hg as [<- | [<- | Hg]].
    + split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_code_id', Rc by exact Hkeys; reflexivity | ].
      intros n Hn. cbn in Hn.
      destruct Hn as [<- | [<- | [<- | []]]]; first [ exact I | assumption ].
    + split; [ right; left; cbn [rename_fact map_fact]; rewrite Rc;
               reflexivity | ].
      intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]]; assumption.
    + cbn [rename_cd cd_unknown_arity_call_witnesses].
      destruct (cd_unknown_arity_call_witnesses cd1) as [ | w ws] eqn:Eu;
        [ destruct Hg | ].
      destruct Hg as [<- | []]. split.
      * right. right. left. cbn [rename_fact map_fact map]. rewrite Rc.
        reflexivity.
      * intros n Hn. cbn in Hn. destruct Hn as [<- | [<- | []]];
          [ assumption | apply Bu; left; reflexivity ].
  - rewrite (Hok L1).
    destruct (fresh b1) as [w1 c1'] eqn:F1, (fresh b) as [w c] eqn:F0.
    destruct (step_fresh sol AP cds1 cds r b1 b c1' c w1 w Hs F1 F0)
      as (r1 & (Hs1 & He1 & Hk1) & Hw & Bw).
    pose proof (sim_keys _ _ _ _ _ _ _ Hs1) as Hkeys1.
    assert (Rc1 : renamed r1 c1 = renamed r0 c1)
      by (rewrite (He1 _ Bc'); exact Rc).
    assert (Bc1 : below (acc_next c1') c1) by exact (below_mono _ _ _ Hk1 Bc').
    exists r1. split; [ | split; [ exact He1 | cbn; exact Hk1 ] ].
    apply sim_add_in; [ exact Hs1 | ]. intros g Hg.
    destruct Hg as [<- | [<- | [<- | [<- | []]]]]; (split;
      [ cbn [rename_fact map_fact]; rewrite ?Hw, ?Rc1; cbn; auto
      | intros n Hn; cbn in Hn;
        repeat match goal with
               | H : _ ∨ _ |- _ => destruct H as [H | H]
               | H : False |- _ => destruct H
               end; subst; assumption ]).
Qed.

Lemma step_resolve (r : list (node * node)) (a1 a : acc)
    (syms : list symbol) :
  sim r a1 a -> cds_rel r (acc_next a1) cds1 cds ->
  ∃ r', stepped r a1 r' (resolve_delayed_deps syms a1)
          (resolve_delayed_deps syms a).
Proof.
  intros Hs Hcds. unfold resolve_delayed_deps.
  rewrite (sim_cds1 _ _ _ _ _ _ _ Hs), (sim_cds _ _ _ _ _ _ _ Hs).
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hkeys.
  set (b1 := add_facts (flat_map (apply_dep_facts cds1) (acc_apply_deps a1))
               a1).
  set (b := add_facts (flat_map (apply_dep_facts cds) (acc_apply_deps a)) a).
  assert (Hs1 : sim r b1 b).
  { apply sim_add_in; [ exact Hs | ]. intros g Hg.
    apply in_flat_map in Hg as (d1 & Hd1 & Hg).
    destruct (sim_ads _ _ _ _ _ _ _ Hs d1 Hd1) as (Bd & Ok & Hin).
    destruct (step_apply_dep_facts r (acc_next a1) d1 g Hkeys Hcds Bd Ok Hg)
      as [H1 H2].
    split; [ | exact H2 ].
    apply in_flat_map. exists (rename_ad r d1). split; [ exact Hin | exact H1 ].
  }
  destruct (step_fold_subrel sol AP cds1 cds
              (fun r' b1' => ext r r' (acc_next a1)
                             ∧ (acc_next a1 <= acc_next b1')%positive
                             ∧ cds_rel r' (acc_next b1') cds1 cds)
              (cld_rel cds1 cds r (acc_next a1))
              (fun a d => add_closure_dep cds1 d a)
              (fun a d => add_closure_dep cds d a)
              (acc_closure_deps b1) (acc_closure_deps b)
              (sim_cls _ _ _ _ _ _ _ Hs1)) with (r := r) (a1 := b1) (a := b)
    as (r1 & (Hs2 & He2 & Hk2)).
  - intros r0 c1 r' c1' c' (H1 & H2 & H3) (_ & He & Hk).
    split; [ exact (ext_trans _ _ _ _ _ H2 H1 He) | split; [ lia | ] ].
    exact (cds_rel_ext _ _ _ _ _ _ He Hk H3).
  - intros d1 d r0 c1 c _ Hd (H1 & H2 & H3) Hsc.
    exact (step_closure_dep r (acc_next a1) r0 c1 c d1 d Hsc H1 H2 H3 Hd).
  - intros d a' _. apply grows_add_closure_dep.
  - split; [ apply ext_refl | split; [ cbn; lia | exact Hcds ] ].
  - exact Hs1.
  - set (c1 := List.fold_left _ (acc_closure_deps b1) b1) in *.
    set (c := List.fold_left _ (acc_closure_deps b) b) in *.
    exists r1. split; [ | split; [ exact He2 | cbn; cbn in Hk2; lia ] ].
    pose proof (sim_keys _ _ _ _ _ _ _ Hs2) as Hkeys2.
    apply sim_add_in; [ exact Hs2 | ]. intros g Hg.
    apply in_map_iff in Hg as (s & <- & Hin). split.
    + cbn [rename_fact map_fact]. rewrite renamed_not_made
        by (exact Hkeys2 || discriminate).
      apply (in_map (fun s => Fact_any_source (Node_symbol s))).
      apply among_In. apply among_In in Hin.
      rewrite among_without in Hin |- *. apply andb_true_iff in Hin as [H1 H2].
      rewrite H2, andb_true_r. rewrite among_dedup in H1 |- *.
      apply among_In. apply (sim_syms _ _ _ _ _ _ _ Hs2).
      apply among_In. exact H1.
    + intros n [<- | []]. exact I.
Qed.

End Delayed.

(* ======================================================================== *)
(* The facts within up to poison                                            *)
(* ======================================================================== *)

Ltac fol_tac :=
  cbn [facts_of_list f_alias f_use f_accessor f_constructor f_argument
       f_parameter f_propagate f_alias_if_any_source f_any_usage f_any_source
       f_any_source_if_used];
  rewrite in_flat_map; split;
  [ let g := fresh "g" in let Hg := fresh "Hg" in let Hin := fresh "Hin" in
    intros (g & Hg & Hin); destruct g; cbn in Hin; try contradiction;
    destruct Hin as [Heq | []]; inversion Heq; subst; exact Hg
  | intros H; eexists; split; [ exact H | left; reflexivity ] ].

Section Fol.

Variable M : list fact.

Lemma fol_alias (a b : node) :
  (a, b) ∈ f_alias (facts_of_list M) <-> Fact_alias a b ∈ M.
Proof. fol_tac. Qed.

Lemma fol_use (a b : node) :
  (a, b) ∈ f_use (facts_of_list M) <-> Fact_use a b ∈ M.
Proof. fol_tac. Qed.

Lemma fol_accessor (a : node) (f : field) (b : node) :
  (a, f, b) ∈ f_accessor (facts_of_list M) <-> Fact_accessor a f b ∈ M.
Proof. fol_tac. Qed.

Lemma fol_constructor (a : node) (f : field) (b : node) :
  (a, f, b) ∈ f_constructor (facts_of_list M) <-> Fact_constructor a f b ∈ M.
Proof. fol_tac. Qed.

Lemma fol_argument (a : node) (i : nat) (b : node) :
  (a, i, b) ∈ f_argument (facts_of_list M) <-> Fact_argument a i b ∈ M.
Proof. fol_tac. Qed.

Lemma fol_parameter (a : node) (i : nat) (b : node) :
  (a, i, b) ∈ f_parameter (facts_of_list M) <-> Fact_parameter a i b ∈ M.
Proof. fol_tac. Qed.

Lemma fol_propagate (a b c : node) :
  (a, b, c) ∈ f_propagate (facts_of_list M) <-> Fact_propagate a b c ∈ M.
Proof. fol_tac. Qed.

Lemma fol_alias_if_any_source (a b c : node) :
  (a, b, c) ∈ f_alias_if_any_source (facts_of_list M)
  <-> Fact_alias_if_any_source a b c ∈ M.
Proof. fol_tac. Qed.

Lemma fol_any_usage (a : node) :
  a ∈ f_any_usage (facts_of_list M) <-> Fact_any_usage a ∈ M.
Proof. fol_tac. Qed.

Lemma fol_any_source (a : node) :
  a ∈ f_any_source (facts_of_list M) <-> Fact_any_source a ∈ M.
Proof. fol_tac. Qed.

Lemma fol_any_source_if_used (a b : node) :
  (a, b) ∈ f_any_source_if_used (facts_of_list M)
  <-> Fact_any_source_if_used a b ∈ M.
Proof. fol_tac. Qed.

End Fol.

Lemma inb_true {A : Type} (eq_dec : ∀ a b : A, {a = b} + {a <> b}) (a : A)
    (l : list A) :
  a ∈ l -> inb eq_dec a l = true.
Proof. unfold inb. destruct (in_dec eq_dec a l); [ reflexivity | auto ]. Qed.

Lemma list_within_true {A : Type} (eq_dec : ∀ a b : A, {a = b} + {a <> b})
    (l l' : list A) :
  (∀ a, a ∈ l -> a ∈ l') -> list_within eq_dec l l' = true.
Proof.
  intros H. unfold list_within. apply forallb_forall. intros a Ha.
  destruct (in_dec eq_dec a l') as [ | n ]; [ reflexivity | ].
  exfalso. exact (n (H a Ha)).
Qed.

Section Final.

Variable is_local : field -> bool.
Variable T : tables.
Variables L1 L : list fact.
Variable r : list (node * node).
Variable AP : node -> Prop.

Local Abbreviation F := (facts_of_list L).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation rn := (renamed r).

Hypothesis HS : closed is_local (graph_of_facts F) S.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.

Lemma nodes_alias_r (a b : node) : Fact_alias a b ∈ L -> b ∈ nodes_of_facts F.
Proof.
  intros H. unfold nodes_of_facts. rewrite !in_app_iff. left.
  apply in_flat_map. exists (a, b).
  split; [ apply fol_alias; exact H | right; left; reflexivity ].
Qed.

Lemma nodes_use_r (a b : node) : Fact_use a b ∈ L -> b ∈ nodes_of_facts F.
Proof.
  intros H. unfold nodes_of_facts. rewrite !in_app_iff. right. left.
  apply in_flat_map. exists (a, b).
  split; [ apply fol_use; exact H | right; left; reflexivity ].
Qed.

Lemma unused_of (n : node) :
  n ∈ nodes_of_facts F -> s_has_usage S n = false -> n ∈ U.
Proof.
  intros Hn Hu. apply W3P.in_unused. split; [ | exact Hu ].
  apply in_app_iff. right. exact Hn.
Qed.

Lemma sim_facts_within :
  facts_within_poison F T (rename_facts r (facts_of_list L1)) = true.
Proof.
  unfold facts_within_poison. repeat (apply andb_true_iff; split).
  - apply forallb_forall. intros [x y] Hin. cbn [rename_facts f_alias] in Hin.
    apply in_map_iff in Hin as ([a b] & Heq & Hin).
    injection Heq as <- <-. apply fol_alias in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply mem_pair_In, fol_alias. exact H.
    + apply orb_true_iff. right. inversion Hp as [a' s Hs Ea Eg | | | | ].
      subst. apply W3P.P_alias_U.
      apply (W3P.unused_alias is_local F T HS _ s).
      * exact (unused_of s (nodes_alias_r _ _ Hg) Hs).
      * apply (alias_input _ _ _ HS). cbn [graph_of_facts g_alias].
        apply fol_alias. exact Hg.
  - apply forallb_forall. intros [x y] Hin. cbn [rename_facts f_use] in Hin.
    apply in_map_iff in Hin as ([a b] & Heq & Hin).
    injection Heq as <- <-. apply fol_use in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply mem_pair_In, fol_use. exact H.
    + apply orb_true_iff. right. inversion Hp as [ | a' s Hs | | | ].
      subst.
      assert (Ha : rn a ∈ U).
      { apply (W3P.unused_use is_local F T HS _ s).
        - exact (unused_of s (nodes_use_r _ _ Hg) Hs).
        - cbn [graph_of_facts g_use]. apply fol_use. exact Hg. }
      rewrite (W3P.P_has_usage F T), (W3P.unused_has_usage F T _ Ha),
        (W3P.P_any_source_U F T _ Ha), orb_true_r.
      reflexivity.
  - apply list_within_true. intros [[x fl] y] Hin.
    cbn [rename_facts f_accessor] in Hin.
    apply in_map_iff in Hin as ([[a fl'] b] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_accessor in Hin. apply fol_accessor.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *; [ exact H | inversion Hp ].
  - apply forallb_forall. intros [[x fl] y] Hin.
    cbn [rename_facts f_constructor] in Hin.
    apply in_map_iff in Hin as ([[b fl'] f0] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_constructor in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply inb_true, fol_constructor. exact H.
    + apply orb_true_iff. right.
      inversion Hp as [ | | b' fl'' s Hs Hsrc Hreal | | ].
      subst. unfold poison_constructor_site. rewrite node_eqb_refl.
      cbn [andb]. apply existsb_exists. exists (rn b, fl', s).
      split; [ apply fol_constructor; exact Hg | ].
      rewrite node_eqb_refl, field_eqb_refl. cbn [andb].
      destruct Hs as [Hs | Hs]; rewrite Hs; [ reflexivity | ].
      apply orb_true_r.
  - apply forallb_forall. intros [[x i] y] Hin.
    cbn [rename_facts f_argument] in Hin.
    apply in_map_iff in Hin as ([[f0 i'] w] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_argument in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply inb_true, fol_argument. exact H.
    + apply orb_true_iff. right. inversion Hp as [ | | | s i'' w' HA | ].
      subst. unfold poison_argument_site. rewrite node_eqb_refl.
      cbn [andb]. apply existsb_exists. exists (s, i', rn w).
      split; [ apply fol_argument; exact Hg | ].
      rewrite Nat.eqb_refl, node_eqb_refl. reflexivity.
  - apply list_within_true. intros [[x i] y] Hin.
    cbn [rename_facts f_parameter] in Hin.
    apply in_map_iff in Hin as ([[a i'] b] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_parameter in Hin.
    apply fol_parameter.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *; [ exact H | inversion Hp ].
  - apply forallb_forall. intros [[x y] z] Hin.
    cbn [rename_facts f_propagate] in Hin.
    apply in_map_iff in Hin as ([[a b] c] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_propagate in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *; [ | inversion Hp ].
    apply orb_true_iff. left. apply orb_true_iff. left.
    apply inb_true, fol_propagate. exact H.
  - apply forallb_forall. intros [[x y] z] Hin.
    cbn [rename_facts f_alias_if_any_source] in Hin.
    apply in_map_iff in Hin as ([[a b] c] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_alias_if_any_source in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *; [ | inversion Hp ].
    apply orb_true_iff. left. apply orb_true_iff. left.
    apply inb_true, fol_alias_if_any_source. exact H.
  - apply forallb_forall. intros x Hin.
    cbn [rename_facts f_any_usage] in Hin.
    apply in_map_iff in Hin as (a & <- & Hin). apply fol_any_usage in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply mem_node_In, fol_any_usage. exact H.
    + inversion Hp as [ | | | | s Hs ]. subst. exfalso.
      assert (Hu : s_any_usage S s = true).
      { apply (any_usage_input _ _ _ HS). cbn [graph_of_facts g_any_usage].
        apply fol_any_usage. exact Hg. }
      rewrite (has_usage_any _ _ _ HS s Hu) in Hs. discriminate Hs.
  - apply list_within_true. intros x Hin.
    cbn [rename_facts f_any_source] in Hin.
    apply in_map_iff in Hin as (a & <- & Hin). apply fol_any_source in Hin.
    apply fol_any_source.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *; [ exact H | inversion Hp ].
  - apply forallb_forall. intros [x y] Hin.
    cbn [rename_facts f_any_source_if_used] in Hin.
    apply in_map_iff in Hin as ([a b] & Heq & Hin).
    injection Heq as <- <-. apply fol_any_source_if_used in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *; [ | inversion Hp ].
    apply orb_true_iff. left. apply orb_true_iff. left.
    apply mem_pair_In, fol_any_source_if_used. exact H.
  - reflexivity.
Qed.

End Final.

(* ======================================================================== *)
(* The first rebuilt term                                                   *)
(* ======================================================================== *)

Section Rebuilt.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable ucids : list code_id.
Variable ff : positive.

Local Abbreviation rb := (rebuild_expr F sol pdc ucids ff None).
Local Abbreviation rh := (rebuild_handler F sol pdc ucids ff None).

Lemma plain_named_rebuild (en : rebuild_env) (x : variable)
    (kind : flambda_kind) (d : named) :
  (∀ slot decls vs, d <> Closure_of_set slot decls vs) ->
  plain_named kind (rebuild_named sol en x d) = plain_named kind d
  ∧ projected_value_slots_of_named (rebuild_named sol en x d)
    = projected_value_slots_of_named d.
Proof.
  intros _. destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                          | mf mt c ]; try (split; reflexivity).
  destruct p as [p | p | p | p | p]; try (split; reflexivity);
    destruct p; try (split; reflexivity).
  cbn [rebuild_named]. destruct (field_used sol _ _); split; reflexivity.
Qed.

Lemma plain_make_apply_wrapper (en : rebuild_env) (ap : apply_expr) :
  plain_expr (make_apply_wrapper ff None en ap) = true
  ∧ projected_value_slots (make_apply_wrapper ff None en ap) = [].
Proof.
  unfold make_apply_wrapper. destruct (lookup _ _); [ | split; reflexivity ].
  destruct (forallb _ _); split; reflexivity.
Qed.

(* The first rebuild of a term of the class is of the class, and projects
   no value slot that the term does not. *)
Lemma rebuilt_plain :
  (∀ e, plain_expr e = true -> ∀ en, env_projections en = [] ->
     plain_expr (rb en e) = true
     ∧ incl (projected_value_slots (rb en e)) (projected_value_slots e))
  ∧ (∀ h, plain_handler h = true -> ∀ en dead_check mask,
       env_projections en = [] ->
       plain_handler (rh en dead_check mask h) = true
       ∧ incl (handler_projected_value_slots (rh en dead_check mask h))
           (handler_projected_value_slots h)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> ∀ en, env_projections en = [] ->
              plain_expr (rb en e) = true
              ∧ incl (projected_value_slots (rb en e))
                  (projected_value_slots e))
           (fun h => plain_handler h = true -> ∀ en dead_check mask,
              env_projections en = [] ->
              plain_handler (rh en dead_check mask h) = true
              ∧ incl (handler_projected_value_slots (rh en dead_check mask h))
                  (handler_projected_value_slots h))).
  - intros x kind d body IH Hp en Hpr. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hn Hb].
    destruct (IH Hb (bind_variables en [(x, kind)]) eq_refl) as [P1 P2].
    assert (Pb : incl (projected_value_slots
                         (rb (bind_variables en [(x, kind)]) body))
                   (projected_value_slots (Let x kind d body))).
    { cbn [projected_value_slots]. intros w Hw. apply in_or_app. right.
      exact (P2 w Hw). }
    destruct (named_cases kind d Hn)
      as [(slot & f & id & vs & -> & Hvn) | (Hnc & Hns)].
    + rewrite (rebuild_let_closure F sol pdc ucids ff en x kind slot f id vs
                 body Hpr).
      destruct (is_dead_var sol x kind); [ split; [ reflexivity | ] | ].
      { intros w []. }
      destruct (is_var_used sol x kind); [ | exact (conj P1 Pb) ].
      cbn [plain_expr projected_value_slots rebuild_set
           projected_value_slots_of_named plain_named].
      rewrite Hvn, P1. split; [ reflexivity | exact Pb ].
    + rewrite (rebuild_let_other F sol pdc ucids ff en x kind d body Hpr Hnc
                 Hns).
      destruct (is_dead_var sol x kind); [ split; [ reflexivity | ] | ].
      { intros w []. }
      destruct (is_var_used sol x kind); [ | exact (conj P1 Pb) ].
      destruct (plain_named_rebuild en x kind d Hnc) as [N1 N2].
      cbn [plain_expr projected_value_slots]. rewrite N1, Hn, P1, N2.
      split; [ reflexivity | ].
      intros w Hw. apply in_app_or in Hw as [Hw | Hw];
        [ apply in_or_app; left; exact Hw
        | apply in_or_app; right; apply P2; exact Hw ].
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp en Hpr. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hh Hb].
    cbn [rebuild_expr].
    set (mask := handler_mask sol (handler_is_exn_handler h) h).
    destruct (IH Hb (bind_continuations en [(k, mask)]) eq_refl) as [P1 P2].
    destruct (IHh Hh en true mask Hpr) as [Q1 Q2].
    destruct (among _ _).
    + cbn [plain_expr projected_value_slots].
      split; [ apply andb_true_iff; split; [ exact Q1 | exact P1 ] | ].
      intros w Hw. apply in_app_or in Hw as [Hw | Hw]; apply in_or_app;
        [ left; exact (Q2 w Hw) | right; exact (P2 w Hw) ].
    + split; [ exact P1 | ]. intros w Hw. cbn [projected_value_slots].
      apply in_or_app. right. exact (P2 w Hw).
  - intros handlers body IHh IH Hp en Hpr. cbn [plain_expr] in Hp.
    apply andb_true_iff in Hp as [Hhs Hb]. rewrite forallb_forall in Hhs.
    cbn [rebuild_expr].
    set (en' := bind_continuations en _).
    destruct (IH Hb en' eq_refl) as [P1 P2].
    assert (Hh : ∀ k h, (k, h) ∈ handlers ->
               plain_handler (rh en' false (handler_mask sol false h) h) = true
               ∧ incl (handler_projected_value_slots
                         (rh en' false (handler_mask sol false h) h))
                   (handler_projected_value_slots h))
      by (intros k h Hin; exact (IHh k h Hin (Hhs (k, h) Hin) en' false _
                                   eq_refl)).
    cbn [plain_expr projected_value_slots].
    split.
    + apply andb_true_iff. split; [ | exact P1 ].
      apply forallb_forall. intros [k h1] Hin.
      apply in_map_iff in Hin as ([k' h] & Heq & Hin). injection Heq as <- <-.
      exact (proj1 (Hh k' h Hin)).
    + intros w Hw. apply in_app_or in Hw as [Hw | Hw];
        apply in_or_app; [ left | right; exact (P2 w Hw) ].
      apply in_flat_map in Hw as ([k h1] & Hin & Hw).
      apply in_map_iff in Hin as ([k' h] & Heq & Hin). injection Heq as <- <-.
      apply in_flat_map. exists (k', h). split; [ exact Hin | ].
      exact (proj2 (Hh k' h Hin) w Hw).
  - intros ap _ en _. cbn [rebuild_expr]. unfold rebuild_apply.
    destruct (_ || _); [ split; [ reflexivity | intros w [] ] | ].
    destruct (plain_make_apply_wrapper en
                {| ap_callee := ap_callee ap;
                   ap_call_kind := rewrite_call_kind F sol pdc ucids ap;
                   ap_args := rebuild_arguments F sol en ap;
                   ap_continuation := ap_continuation ap;
                   ap_exn_continuation := ap_exn_continuation ap;
                   ap_exn_extra_args := rebuild_exn_extra_args sol en ap;
                   ap_args_arity := ap_args_arity ap;
                   ap_return_arity := ap_return_arity ap |}) as [H1 H2].
    rewrite H2. split; [ exact H1 | intros w [] ].
  - intros ac _ en _. cbn [rebuild_expr]. unfold rebuild_apply_cont.
    destruct (rewrite_apply_cont sol en ac);
      (split; [ reflexivity | intros w [] ]).
  - intros s arms _ en _. cbn [rebuild_expr]. unfold rebuild_switch.
    destruct (Keyed.is_empty _); (split; [ reflexivity | intros w [] ]).
  - intros _ en _. split; [ reflexivity | intros w [] ].
  - intros params md hb IH Hp en dc mask Hpr. cbn [plain_handler] in Hp.
    cbn [rebuild_handler plain_handler handler_projected_value_slots].
    destruct (dc && existsb _ _).
    + split; [ reflexivity | intros w [] ].
    + exact (IH Hp (bind_variables en (with_kinds params (hm_params_kinds md)))
               eq_refl).
Qed.

End Rebuilt.

Lemma static_names_plain (f : static_binding -> list positive) :
  (∀ e, plain_expr e = true -> static_names f e = [])
  ∧ (∀ h, plain_handler h = true -> handler_static_names f h = []).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> static_names f e = [])
           (fun h => plain_handler h = true -> handler_static_names f h = []));
    cbn [plain_expr plain_handler static_names handler_static_names];
    try reflexivity.
  - intros x kind d body IH H. apply andb_true_iff in H as [_ H]. exact (IH H).
  - intros bindings body _ _ H. discriminate H.
  - intros k h body IHh IH H. apply andb_true_iff in H as [H1 H2].
    rewrite (IHh H1), (IH H2). reflexivity.
  - intros handlers body IHh IH H. apply andb_true_iff in H as [H1 H2].
    rewrite (IH H2), app_nil_r. rewrite forallb_forall in H1.
    induction handlers as [ | [k h] handlers IHl]; [ reflexivity | ].
    cbn [flat_map]. rewrite (IHh k h (or_introl eq_refl) (H1 _ (or_introl
      eq_refl))).
    apply IHl; [ intros k' h' Hin; exact (IHh k' h' (or_intror Hin)) | ].
    intros x Hx. exact (H1 x (or_intror Hx)).
  - intros params md hb IH H. exact (IH H).
Qed.

Lemma unit_codes_plain :
  (∀ e, plain_expr e = true -> FlambdaReaperFlowSpec.unit_codes e = [])
  ∧ (∀ h, plain_handler h = true ->
       FlambdaReaperFlowSpec.handler_unit_codes h = []).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> FlambdaReaperFlowSpec.unit_codes e
                                            = [])
           (fun h => plain_handler h = true ->
                     FlambdaReaperFlowSpec.handler_unit_codes h = []));
    cbn [plain_expr plain_handler FlambdaReaperFlowSpec.unit_codes
         FlambdaReaperFlowSpec.handler_unit_codes];
    try reflexivity.
  - intros x kind d body IH H. apply andb_true_iff in H as [_ H]. exact (IH H).
  - intros bindings body _ _ H. discriminate H.
  - intros k h body IHh IH H. apply andb_true_iff in H as [H1 H2].
    rewrite (IHh H1), (IH H2). reflexivity.
  - intros handlers body IHh IH H. apply andb_true_iff in H as [H1 H2].
    rewrite (IH H2), app_nil_r. rewrite forallb_forall in H1.
    induction handlers as [ | [k h] handlers IHl]; [ reflexivity | ].
    cbn [flat_map]. rewrite (IHh k h (or_introl eq_refl) (H1 _ (or_introl
      eq_refl))).
    apply IHl; [ intros k' h' Hin; exact (IHh k' h' (or_intror Hin)) | ].
    intros x Hx. exact (H1 x (or_intror Hx)).
  - intros params md hb IH H. exact (IH H).
Qed.

(* ======================================================================== *)
(* The unit                                                                 *)
(* ======================================================================== *)

(* The accumulator and the environment with which [traverse_unit]
   traverses the unit. *)
Definition start_acc : acc :=
  add_fact (Fact_any_usage (Node_made 2))
    (snd (fresh (snd (fresh (add_fact (Fact_any_source Node_all_constants)
                                empty_acc))))).

Definition unit_env (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) : traverse_env :=
  {| FlambdaReaperTraversal.env_conts :=
       [(unit_exn u, [Node_made 2]); (unit_return u, [Node_made 1])];
     env_current_code_id := None;
     env_should_preserve_direct_calls := should_preserve_of_flag flag;
     env_value_slots_to_keep := projected_value_slots e;
     env_unit_code_ids := static_names all_code_ids_of_binding e;
     env_set_closures := set_closures e |}.

Definition unit_end (syms : list symbol) (a : acc) : acc :=
  resolve_delayed_deps syms (add_fact (Fact_any_usage (Node_made 1)) a).

Lemma traverse_unit_eq (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  traverse_unit flag u e
  = facts_of_list (acc_facts (unit_end (static_names symbols_of_binding e)
                                (traverse (unit_env flag u e) e start_acc))).
Proof. reflexivity. Qed.

Lemma sim_start (sol : solution) (AP : node -> Prop) :
  sim sol AP [] [] [] start_acc start_acc.
Proof.
  constructor; cbn [start_acc acc_facts acc_apply_deps acc_closure_deps
                    acc_symbols acc_code_deps add_fact add_facts fresh snd
                    empty_acc].
  - intros g Hg. left. destruct g; exact Hg.
  - intros g Hg n Hn. cbn in Hg.
    destruct Hg as [<- | [<- | []]]; cbn in Hn;
      destruct Hn as [<- | []]; cbn; first [ exact I | lia ].
  - intros d [].
  - constructor.
  - apply incl_refl.
  - intros p [].
  - intros p [].
  - reflexivity.
  - reflexivity.
Qed.

Lemma grows_resolve (syms : list symbol) (a : acc) :
  grows a (resolve_delayed_deps syms a).
Proof.
  unfold resolve_delayed_deps. eapply grows_trans; [ apply grows_add | ].
  eapply grows_trans; [ | apply grows_add ].
  apply grows_fold. intros a' d _. apply grows_add_closure_dep.
Qed.

Lemma grows_unit_end (syms : list symbol) (a : acc) :
  grows a (unit_end syms a).
Proof.
  unfold unit_end. eapply grows_trans; [ apply grows_add | ].
  apply grows_resolve.
Qed.

Lemma renamed_start (r : list (node * node)) (n : node) :
  ext [] r 3 -> below 3 n -> renamed r n = n.
Proof. intros He Hb. rewrite (He n Hb). reflexivity. Qed.

(* The traversal of the term after the code, and the end of the unit. *)
Lemma step_body_end (F : facts) (sol : solution) (pdc : bool)
    (pres : should_preserve_direct_calls) (ucids prepared : list code_id)
    (ff : positive) (cds1 cds : finite_map code_dep) (Lfin : list fact)
    (AP : node -> Prop) (args_cond : apply_expr -> bool)
    (Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
              s_has_usage sol x = true -> s_has_usage sol s = true)
    (Hcode : ∀ id, apply_code_ok sol prepared id = true ->
               code_ok cds1 cds id)
    (Hargs : ∀ en ap, args_cond ap = true ->
       Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap))
    (env1 env : traverse_env) (body : expr) (en : rebuild_env)
    (r : list (node * node)) (b1 b : acc) (syms : list symbol)
    (ke kr : continuation) :
  plain_expr body = true -> env_projections en = [] -> rconts en = [] ->
  plain_rebuild_expr F sol pdc pres ucids prepared [] body = true ->
  calls_ok args_cond body = true ->
  sim sol AP cds1 cds r b1 b -> cds_rel r (acc_next b1) cds1 cds ->
  ext [] r 3 -> (3 <= acc_next b1)%positive ->
  tconts env1 = [(ke, [Node_made 2]); (kr, [Node_made 1])] ->
  tconts env = [(ke, [Node_made 2]); (kr, [Node_made 1])] ->
  env_current_code_id env1 = env_current_code_id env ->
  envs_ok pres ucids env1 env ->
  Lfin = acc_facts (unit_end syms (traverse env body b)) ->
  ∃ r', sim sol AP cds1 cds r'
          (unit_end syms
             (traverse env1 (rebuild_expr F sol pdc ucids ff None en body) b1))
          (unit_end syms (traverse env body b)).
Proof.
  intros Hb Hpr Hen Hplr Hco Hs Hcds He Hk E1 E0 Ec Henvs ->.
  destruct Henvs as (Ep & Ep' & Es & Eu & Eu').
  destruct (proj1 (step_traverse F sol pdc pres ucids prepared ff cds1 cds _
                     AP args_cond Hacc Hcode Hargs) body Hb en env1 env r b1 b
                Hpr) as (r1 & S1).
  - rewrite Hen. exact Hplr.
  - exact Hs.
  - constructor; [ | exact Ec | exact Ep | exact Es | exact Eu ].
    intros c _. rewrite Hen, E1, E0. cbn [lookup].
    destruct (Pos.eqb c ke); [ | destruct (Pos.eqb c kr) ];
      [ | | reflexivity ];
      (split; [ cbn; rewrite renamed_start by (exact He || (cbn; lia));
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
                       (traverse env1 (rebuild_expr F sol pdc ucids ff None en
                                         body) b1))
                    (add_fact (Fact_any_usage (Node_made 1))
                       (traverse env body b))).
    { apply sim_add_in; [ exact Hs1 | ]. intros g [<- | []].
      split; [ left; cbn [rename_fact map_fact];
               rewrite renamed_start by (exact He' || (cbn; lia));
               reflexivity | ].
      intros n [<- | []]. cbn. lia. }
    destruct (step_resolve sol AP cds1 cds r1 _ _ syms Hs2)
      as (r2 & (Hs3 & _)).
    + exact (cds_rel_ext _ _ _ _ _ _ He1 Hk1 Hcds).
    + exists r2. exact Hs3.
Qed.

Definition no_symbol (b : static_binding) : bool :=
  match b with
  | Bind_symbol _ _ => false
  | Bind_code _ _ | Bind_deleted_code _ => true
  end.

Lemma static_fold_id (env : traverse_env) (bs : list static_binding) :
  forallb no_symbol bs = true ->
  ∀ a, List.fold_left (fun a b => traverse_static_binding env b a) bs a = a.
Proof.
  induction bs as [ | b bs IH]; intros H a; [ reflexivity | ].
  cbn [forallb] in H. apply andb_true_iff in H as [H1 H2].
  cbn [List.fold_left]. destruct b; try discriminate H1; cbn; exact (IH H2 a).
Qed.

Lemma plain_no_symbol (bs : list static_binding) :
  forallb plain_binding bs = true -> forallb no_symbol bs = true.
Proof.
  intros H. rewrite forallb_forall in H |- *. intros b Hb.
  specialize (H b Hb). destruct b; [ reflexivity | reflexivity | ].
  discriminate H.
Qed.

Lemma rbind_no_symbol (F : facts) (sol : solution) (pdc : bool)
    (ucids : list code_id) (ff : positive) (bs : list static_binding) :
  forallb plain_binding bs = true ->
  forallb no_symbol (map (rbind F sol pdc ucids ff) bs) = true.
Proof.
  intros H. rewrite forallb_forall in H |- *. intros b Hb.
  apply in_map_iff in Hb as (b0 & <- & Hb). specialize (H b0 Hb).
  destruct b0; cbn; [ destruct (is_code_id_used sol id) | | ];
    try reflexivity; discriminate H.
Qed.

Lemma plain_rebuild_term (F : facts) (sol : solution) (pdc : bool)
    (pres : should_preserve_direct_calls) (e : expr) :
  plain_expr e = true ->
  plain_rebuild F sol pdc pres e
  = plain_rebuild_expr F sol pdc pres (static_names code_ids_bound e)
      (unit_code_ids_prepared e) [] e.
Proof. destruct e; try reflexivity. discriminate. Qed.

Lemma facts_within_eq (is_local : field -> bool) (T : tables) (F : facts)
    (L1 L : list fact) (r : list (node * node)) (AP : node -> Prop) :
  F = facts_of_list L ->
  closed is_local (graph_of_facts F) (solution_of_tables T) ->
  (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) AP (rename_fact r g) L) ->
  facts_within_poison F T (rename_facts r (facts_of_list L1)) = true.
Proof.
  intros -> HS Hok. exact (sim_facts_within is_local T L1 L r AP HS Hok).
Qed.

Lemma closed_accessor (is_local : field -> bool) (T : tables) (F : facts)
    (L : list fact) :
  F = facts_of_list L ->
  closed is_local (graph_of_facts F) (solution_of_tables T) ->
  ∀ x f s, Fact_accessor x f s ∈ L ->
    s_has_usage (solution_of_tables T) x = true ->
    s_has_usage (solution_of_tables T) s = true.
Proof.
  intros -> HS x f s Hin Hu. apply (has_usage_accessor _ _ _ HS x f s Hu).
  cbn [graph_of_facts g_accessor]. apply fol_accessor. exact Hin.
Qed.

Lemma keys_made_renaming_ok (r : list (node * node)) (e : expr) :
  keys_made r -> renaming_ok r e = true.
Proof.
  intros Hk. unfold renaming_ok. apply forallb_forall. intros [a b] Hin.
  destruct (Hk (a, b) Hin) as (m & Hm). cbn in Hm. subst a. reflexivity.
Qed.

Section Rbind.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable ucids : list code_id.
Variable ff : positive.

Local Abbreviation rbind := (rbind F sol pdc ucids ff).

Lemma rbind_pvs (bs : list static_binding) :
  forallb plain_binding bs = true ->
  incl (flat_map binding_projected_value_slots (map rbind bs))
    (flat_map binding_projected_value_slots bs).
Proof.
  intros H w Hw. apply in_flat_map in Hw as (b1 & Hb1 & Hw).
  apply in_map_iff in Hb1 as (b & <- & Hb). apply in_flat_map.
  exists b. split; [ exact Hb | ]. rewrite forallb_forall in H.
  specialize (H b Hb). destruct b as [id c | id | s const];
    cbn [plain_binding] in H; cbn [rbind] in Hw; try discriminate H;
    [ | exact Hw ].
  destruct (is_code_id_used sol id); [ | destruct Hw ].
  destruct c as [params mc ret exn md body].
  cbn [binding_projected_value_slots code_projected_value_slots rebuild_code]
    in Hw |- *.
  cbn [code_body] in H.
  revert Hw. destruct (existsb _ _); [ intros [] | intros Hw ].
  exact (proj2 (proj1 (rebuilt_plain F sol pdc ucids ff) body H
                  (bind_variables empty_env
                     ((mc, Value)
                      :: with_kinds params (unarize (cm_params_arity md))))
                  eq_refl)
           w Hw).
Qed.

Lemma rbind_code_ids (bs : list static_binding) :
  flat_map all_code_ids_of_binding (map rbind bs)
  = flat_map all_code_ids_of_binding bs.
Proof.
  induction bs as [ | b bs IH]; [ reflexivity | ]. cbn [map flat_map].
  rewrite IH. f_equal.
  destruct b; cbn; try destruct (is_code_id_used sol _); reflexivity.
Qed.

Lemma rbind_symbols (bs : list static_binding) :
  flat_map symbols_of_binding (map rbind bs) = flat_map symbols_of_binding bs.
Proof.
  induction bs as [ | b bs IH]; [ reflexivity | ]. cbn [map flat_map].
  rewrite IH. f_equal.
  destruct b; cbn; try destruct (is_code_id_used sol _); reflexivity.
Qed.

End Rbind.

Lemma code_ids_of_bindings (bs : list static_binding) :
  flat_map all_code_ids_of_binding bs = flat_map code_ids_bound bs.
Proof.
  induction bs as [ | b bs IH]; [ reflexivity | ]. cbn [flat_map].
  rewrite IH. destruct b; reflexivity.
Qed.

Lemma plain_unit_cases (e : expr) :
  plain_unit e = true ->
  (∃ bs body, e = Let_static bs body ∧ forallb plain_binding bs = true
              ∧ distinct (flat_map code_ids_bound bs) = true
              ∧ plain_expr body = true)
  ∨ plain_expr e = true.
Proof.
  destruct e; cbn [plain_unit]; intros H; try (right; exact H).
  left. apply andb_true_iff in H as [H H3]. apply andb_true_iff in H as [H1 H2].
  eexists _, _. split; [ reflexivity | auto ].
Qed.

Lemma calls_ok_true :
  (∀ e, calls_ok (fun _ => true) e = true)
  ∧ (∀ h, handler_calls_ok (fun _ => true) h = true).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => calls_ok (fun _ => true) e = true)
           (fun h => handler_calls_ok (fun _ => true) h = true));
    cbn [calls_ok handler_calls_ok]; auto.
  - intros k h body H1 H2. rewrite H1, H2. reflexivity.
  - intros handlers body H1 H2. rewrite H2, andb_true_r.
    apply forallb_forall. intros [k h] Hin. exact (H1 k h Hin).
Qed.

Lemma unit_calls_ok_true (e : expr) : unit_calls_ok (fun _ => true) e = true.
Proof.
  destruct e; try apply (proj1 calls_ok_true). cbn [unit_calls_ok].
  rewrite (proj1 calls_ok_true), andb_true_r. apply forallb_forall.
  intros b _. destruct b; try reflexivity. apply (proj1 calls_ok_true).
Qed.

Lemma unit_calls_ok_term (P : apply_expr -> bool) (e : expr) :
  plain_expr e = true -> unit_calls_ok P e = calls_ok P e.
Proof. destruct e; try reflexivity. discriminate. Qed.

(* The facts of the unit and those of its first rebuild, related by a
   renaming; an argument is given poison only where [AP]. *)
Theorem plain_unit_facts (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) (AP : node -> Prop)
    (args_cond : apply_expr -> bool) :
  (∀ en ap, args_cond ap = true ->
     Forall2 (arg_le AP)
       (rebuild_arguments (traverse_unit flag u e) (solution_of_tables T) en
          ap)
       (ap_args ap)) ->
  unit_calls_ok args_cond e = true ->
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  ∃ (r : list (node * node)) (L1 L : list fact),
    traverse_unit flag u e = facts_of_list L
    ∧ traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)
      = facts_of_list L1
    ∧ keys_made r
    ∧ (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) AP (rename_fact r g) L).
Proof.
  intros Hargs Hco Hpu Hcc Hpr Hcl.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  rewrite E1. unfold rebuild_unit.
  set (F := traverse_unit flag u e) in *.
  set (sol := solution_of_tables T) in *.
  set (ucids := static_names code_ids_bound e) in *.
  set (ff := fresh_name (names_of e)).
  set (pres := should_preserve_of_flag flag) in *.
  set (prepared := unit_code_ids_prepared e).
  set (e1 := rebuild_expr F sol pdc ucids ff None empty_env e).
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
      set (bs1 := map (rbind F sol pdc ucids ff) bs).
      set (body1 := rebuild_expr F sol pdc ucids ff None
                      (bind_variables empty_env []) body).
      assert (Ee1 : e1 = Let_static bs1 body1).
      { unfold e1, bs1.
        rewrite <- (rebuild_bindings_plain F sol pdc ucids ff empty_env bs Hpb).
        reflexivity. }
      destruct (proj1 (rebuilt_plain F sol pdc ucids ff) body Hb
                  (bind_variables empty_env []) eq_refl) as [P1 P2].
      assert (Hstb1 : ∀ f, static_names f body1 = [])
        by (intros f; exact (proj1 (static_names_plain f) body1 P1)).
      unfold A. rewrite Ee1.
      set (env1 := unit_env flag u (Let_static bs1 body1)).
      set (env := unit_env flag u (Let_static bs body)).
      cbn [traverse].
      rewrite (static_fold_id env1 bs1 (rbind_no_symbol F sol pdc ucids ff bs
                                          Hpb)).
      rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)).
      set (P1' := List.fold_left (fun a b => prepare_binding b a) bs1
                    start_acc).
      set (P0 := List.fold_left (fun a b => prepare_binding b a) bs start_acc).
      destruct (step_prepare_bindings F sol pdc ucids ff AP bs [] start_acc
                  start_acc (sim_start sol AP) eq_refl eq_refl)
        as (r1 & S1 & HaP & HcP & Hcds1).
      { intros id cd1 L. discriminate L. }
      { intros id _. reflexivity. }
      { exact Hpb. }
      { apply distinct_NoDup. exact Hd. }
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
        apply (Hn1 (rebuild_code F sol pdc ucids ff None id c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind]. unfold is_code_id_used.
        rewrite Hu. reflexivity. }
      unfold plain_rebuild in Hpr. cbv beta zeta iota in Hpr.
      apply andb_true_iff in Hpr as [Hprs Hprb0].
      assert (Hprb : ∀ id c, Bind_code id c ∈ bs ->
                plain_rebuild_expr F sol pdc pres ucids prepared []
                  (code_body c) = true).
      { intros id c Hc. rewrite forallb_forall in Hprs. exact (Hprs _ Hc). }
      assert (Hused : ∀ id c, Bind_code id c ∈ bs ->
                is_code_id_used sol id = true -> lookup id cds1 <> None).
      { intros id c Hc Hu. unfold cds1, P1'.
        apply (prepare_fold_lookup_some id
                 (rebuild_code F sol pdc ucids ff None id c)).
        unfold bs1. apply in_map_iff. exists (Bind_code id c).
        split; [ | exact Hc ]. cbn [rbind]. rewrite Hu. reflexivity. }
      assert (Henvs : envs_ok pres ucids env1 env).
      { split; [ reflexivity | split; [ reflexivity | split ] ].
        - cbn [env1 env unit_env env_value_slots_to_keep
               projected_value_slots].
          intros w Hw. apply in_app_or in Hw as [Hw | Hw]; apply in_or_app.
          + left. exact (rbind_pvs F sol pdc ucids ff bs Hpb w Hw).
          + right. exact (P2 w Hw).
        - cbn [env1 env unit_env env_unit_code_ids static_names].
          unfold bs1. rewrite rbind_code_ids, Hstb, Hstb1. split;
            [ reflexivity | ].
          unfold ucids. cbn [static_names]. rewrite Hstb.
          rewrite code_ids_of_bindings. reflexivity. }
      set (B1 := List.fold_left (fun a b => traverse_binding env1 b a) bs1 P1').
      set (B0 := List.fold_left (fun a b => traverse_binding env b a) bs P0).
      destruct (step_traverse_bindings F sol pdc pres ucids prepared ff cds1
                  cds (acc_facts A) AP args_cond Hacc Hcode Hargs env1 env bs
                  r1 P1' P0 (proj1 S1) Hcds1 Hpb Hprb Hused Hcob' Henvs)
        as (r2 & S2).
      { unfold A. fold env. cbn [traverse].
        rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)). fold P0.
        eapply incl_tran; [ | apply grows_facts, grows_unit_end ].
        apply grows_facts. apply (proj1 grows_traverse). exact Hb. }
      fold B1 B0 in S2.
      destruct S1 as (_ & He1 & Hk1). destruct S2 as (Hs2 & He2 & Hk2).
      destruct (step_body_end F sol pdc pres ucids prepared ff cds1 cds
                  (acc_facts A) AP args_cond Hacc Hcode Hargs env1 env body
                  (bind_variables empty_env []) r2 B1 B0 syms (unit_exn u)
                  (unit_return u) Hb eq_refl eq_refl Hprb0 Hcob Hs2)
        as (r3 & Hs3).
      + exact (cds_rel_ext _ _ _ _ _ _ He2 Hk2 Hcds1).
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
        rewrite rbind_symbols, Hstb, Hstb1. reflexivity.
    - assert (Hst : ∀ f, static_names f e = [])
        by (intros f; exact (proj1 (static_names_plain f) e Hplain)).
      destruct (proj1 (rebuilt_plain F sol pdc ucids ff) e Hplain empty_env
                  eq_refl) as [P1 P2].
      assert (Hst1 : ∀ f, static_names f e1 = [])
        by (intros f; exact (proj1 (static_names_plain f) e1 P1)).
      destruct (step_body_end F sol pdc pres ucids prepared ff [] []
                  (acc_facts A) AP args_cond Hacc (fun id _ H => H) Hargs
                  (unit_env flag u e1) (unit_env flag u e) e empty_env []
                  start_acc start_acc syms (unit_exn u) (unit_return u)
                  Hplain eq_refl eq_refl) as (r & Hs).
      + rewrite (plain_rebuild_term F sol pdc pres e Hplain) in Hpr.
        exact Hpr.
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

(* The statement [plain_within_statement] of
   FlambdaReaperUnboxingRefinesWithin5Spec.v. *)
Theorem plain_within_sim (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ facts_within_poison (traverse_unit flag u e) T
        (rename_facts r
           (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
      = true.
Proof.
  intros Hpu Hcc Hpr Hcl.
  destruct (plain_unit_facts flag is_local u e T cannot_change pdc
              (fun _ => True) (fun _ => true)
              (fun en ap _ => rebuild_arguments_le _ _ en ap)
              (unit_calls_ok_true e) Hpu Hcc Hpr Hcl)
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1.
  exact (facts_within_eq is_local T _ L1 L r (fun _ => True) HF
           (FlambdaReaperSolutionProofs.check_closed_sound is_local _ T Hcl)
           Hok).
Qed.

(* ======================================================================== *)
(* The fields given poison                                                  *)
(* ======================================================================== *)

(* What the proofs below read of the tables besides that they are closed:
   a node passes its any usage to each of its sources, and its usages to
   each of its sources with no any usage. Least tables have it
   ([least_tables_ok]), and so do the tables of the compiler's schedule
   (FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v). *)
Definition sources_pass (T : tables) : Prop :=
  ∀ x y : node,
    s_sources (solution_of_tables T) x y = true ->
    (s_any_usage (solution_of_tables T) x = true ->
     s_any_usage (solution_of_tables T) y = true)
    ∧ (s_any_usage (solution_of_tables T) y = false ->
       ∀ u, s_usages (solution_of_tables T) x u = true ->
       s_usages (solution_of_tables T) y u = true).

Definition tables_ok (F : facts) (T : tables) : Prop :=
  check_closed (fun _ => false) F T = true ∧ sources_pass T.

Section LeastGen.

Variable F : facts.
Variable T : tables.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation no_local := (fun _ : field => false).

Hypothesis HT : tables_ok F T.

(* A field of [F] given poison where its node or the field has no use,
   of a node that has a source, meets [poison_constructor_ok]. *)
Lemma constructor_site_ok_g (b : node) (relation : field) (s : node) :
  (b, relation, s) ∈ f_constructor F ->
  s_has_usage S s = false ∨ s_field_used S b relation = false ->
  s_has_source S b = true -> is_real_field relation = true ->
  poison_constructor_ok no_local F T b relation Node_all_constants = true.
Proof.
  intros Hc Hr Hsrc Hreal.
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound no_local F T
                (proj1 HT)) as HS.
  assert (Hcg : g_constructor G b relation s) by exact Hc.
  unfold poison_constructor_ok. repeat (apply andb_true_iff; split).
  - apply node_eqb_refl.
  - exact Hreal.
  - apply existsb_exists. exists (b, relation, s).
    split; [ exact Hc | rewrite node_eqb_refl, field_eqb_refl; reflexivity ].
  - apply forallb_forall. intros [[t rel'] base] Hin.
    destruct (field_eqb rel' relation) eqn:Er; [ | reflexivity ].
    apply field_eqb_eq in Er. subst rel'. cbn [andb].
    assert (Hag : g_accessor G t relation base) by exact Hin.
    destruct (s_alias P t Node_all_constants) eqn:Ea;
      [ rewrite orb_true_r; reflexivity | rewrite orb_false_r ].
    apply negb_true_iff. apply not_true_is_false. intros Hi.
    assert (Ht : s_has_usage S t = true).
    { destruct (s_has_usage S t) eqn:E; [ reflexivity | exfalso ].
      assert (HtU : t ∈ U).
      { apply W3P.in_unused. split; [ | exact E ].
        apply in_app_iff. right. exact (W3P.nodes_accessor F t relation base
                                          Hin). }
      rewrite (W3P.P_alias_U F T t HtU) in Ea. discriminate Ea. }
    apply orb_true_iff in Hi as [Hi | Hi];
      [ apply orb_true_iff in Hi as [Hi | Hi];
        [ apply orb_true_iff in Hi as [Hi | Hi] | ] | ];
      try discriminate Hi;
      try (rewrite andb_false_l in Hi; discriminate Hi);
      apply andb_true_iff in Hi as [H1 H2]; apply negb_true_iff in H2.
    + (* The uses of the field. *)
      change (s_usages S b base = true) in H1.
      change (s_any_usage S b = false) in H2.
      destruct Hr as [Hr | Hr].
      * pose proof (alias_constructor_usage _ _ _ HS b base relation t s Hcg
                      H1 H2 Hag) as Hal.
        rewrite (has_usage_alias _ _ _ HS t s Ht Hal) in Hr. discriminate Hr.
      * rewrite (field_used_usage _ _ _ HS b relation s base t Hcg H1 Hag Ht)
          in Hr.
        discriminate Hr.
    + (* The sources of the base. *)
      change (s_sources S base b = true) in H1.
      destruct (W3P.P_any_source_false F T base H2) as [H2' _].
      destruct Hr as [Hr | Hr].
      * pose proof (alias_accessor_source _ _ _ HS base b relation t s Hag
                      H1 H2' Hcg) as Hal.
        rewrite (has_usage_alias _ _ _ HS t s Ht Hal) in Hr. discriminate Hr.
      * assert (Hb : s_any_usage S b = false).
        { destruct (s_any_usage S b) eqn:E; [ | reflexivity ].
          rewrite (field_used_any_usage _ _ _ HS b relation s Hcg E eq_refl)
            in Hr.
          discriminate Hr. }
        destruct (proj2 HT base b H1) as [Hsa Hsu].
        assert (Hbase : s_any_usage S base = false).
        { destruct (s_any_usage S base) eqn:E; [ | reflexivity ].
          rewrite (Hsa eq_refl) in Hb. discriminate Hb. }
        pose proof (usages_accessor _ _ _ HS t relation base Hag Hbase)
          as Hub.
        pose proof (Hsu Hb base Hub) as Hu.
        rewrite (field_used_usage _ _ _ HS b relation s base t Hcg Hu Hag Ht)
          in Hr.
        discriminate Hr.
  - exact (W3P.P_has_source_S F T b Hsrc).
  - rewrite andb_false_r. reflexivity.
Qed.

End LeastGen.

(* ======================================================================== *)
(* The fields given poison, in the least tables                             *)
(* ======================================================================== *)

Section Least.

Variable F : facts.
Variable T : tables.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation no_local := (fun _ : field => false).

Hypothesis HL : FlambdaReaperLeastSpec.least_solution no_local F T.

Lemma least_closed : closed no_local G S.
Proof.
  exact (FlambdaReaperSolutionProofs.check_closed_sound no_local F T
           (proj1 HL)).
Qed.

Lemma derivable_holds (a : FlambdaReaperLeastSpec.atom) :
  FlambdaReaperLeastSpec.derivable no_local G S a ->
  FlambdaReaperLeastSpec.holds S a = true.
Proof.
  intros H. exact (proj2 (FlambdaReaperLeastProofs.least_solution_exact
                            no_local F T a HL) H).
Qed.

(* The allocations of a node have any usage where it has. *)
Lemma sources_any_usage (a : FlambdaReaperLeastSpec.atom) :
  FlambdaReaperLeastSpec.derivable no_local G S a ->
  match a with
  | FlambdaReaperLeastSpec.Atom_sources x y =>
    s_any_usage S x = true -> s_any_usage S y = true
  | _ => True
  end.
Proof.
  intros H. induction H; try exact I; auto.
  intros Hto. apply IHderivable1.
  apply (any_usage_alias _ _ _ least_closed to_ from Hto).
  exact (derivable_holds _ H1).
Qed.

(* A use of a node with an allocation and no [any_usage] on the way is a
   use of the allocation: the least tables derive the sources along
   aliases, and the closed tables give the uses back along them. *)
Lemma sources_usages (a : FlambdaReaperLeastSpec.atom) :
  FlambdaReaperLeastSpec.derivable no_local G S a ->
  match a with
  | FlambdaReaperLeastSpec.Atom_sources x y =>
    s_any_usage S y = false -> ∀ u, s_usages S x u = true ->
    s_usages S y u = true
  | _ => True
  end.
Proof.
  intros H. induction H; try exact I; auto.
  intros Hy u Hu. apply (IHderivable1 Hy u).
  pose proof (derivable_holds _ H1) as Ha. cbn [FlambdaReaperLeastSpec.holds]
    in Ha.
  pose proof (sources_any_usage _ H) as Hsf. cbn iota in Hsf.
  assert (Hf : s_any_usage S from = false).
  { destruct (s_any_usage S from) eqn:E; [ | reflexivity ].
    rewrite (Hsf eq_refl) in Hy. discriminate Hy. }
  assert (Ht : s_any_usage S to_ = false).
  { destruct (s_any_usage S to_) eqn:E; [ | reflexivity ].
    rewrite (any_usage_alias _ _ _ least_closed to_ from E Ha) in Hf.
    discriminate Hf. }
  exact (usages_alias _ _ _ least_closed to_ from u Hu Ht Ha Hf).
Qed.

(* The least tables pass the sources. *)
Lemma least_tables_ok : tables_ok F T.
Proof.
  split; [ exact (proj1 HL) | ].
  intros x y H.
  pose proof (proj2 HL (FlambdaReaperLeastSpec.Atom_sources x y) H) as Hd.
  split.
  - exact (sources_any_usage _ Hd).
  - exact (sources_usages _ Hd).
Qed.

Lemma constructor_site_ok (b : node) (relation : field) (s : node) :
  (b, relation, s) ∈ f_constructor F ->
  s_has_usage S s = false ∨ s_field_used S b relation = false ->
  s_has_source S b = true -> is_real_field relation = true ->
  poison_constructor_ok no_local F T b relation Node_all_constants = true.
Proof. exact (constructor_site_ok_g F T least_tables_ok b relation s). Qed.

End Least.

(* The fields given poison by the first rebuild of a unit of the class, in
   the least tables with no local field: the conditions of
   [poison_sites_met] on fields. *)
Theorem plain_constructor_sites_sim (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  FlambdaReaperLeastSpec.least_solution (fun _ => false)
    (traverse_unit flag u e) T ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ facts_within_poison (traverse_unit flag u e) T
        (rename_facts r
           (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
      = true
    ∧ forallb
        (fun '(b, relation, f) =>
           inb node_field_node_eq_dec (b, relation, f)
             (f_constructor (traverse_unit flag u e))
           || poison_constructor_ok (fun _ => false) (traverse_unit flag u e)
                T b relation f)
        (f_constructor
           (rename_facts r
              (traverse_unit flag u
                 (first_rebuild flag u e T cannot_change pdc))))
      = true.
Proof.
  intros Hpu Hcc Hpr HL.
  destruct (plain_unit_facts flag (fun _ => false) u e T cannot_change pdc
              (fun _ => True) (fun _ => true)
              (fun en ap _ => rebuild_arguments_le _ _ en ap)
              (unit_calls_ok_true e) Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1. split.
  - exact (facts_within_eq (fun _ => false) T _ L1 L r (fun _ => True) HF
             (FlambdaReaperSolutionProofs.check_closed_sound _ _ T (proj1 HL))
             Hok).
  - rewrite HF in HL |- *. apply forallb_forall.
    intros [[x rel] y] Hin. cbn [rename_facts f_constructor] in Hin.
    apply in_map_iff in Hin as ([[b rel'] f0] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_constructor in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply inb_true, fol_constructor. exact H.
    + apply orb_true_iff. right.
      inversion Hp as [ | | b' fl s Hs Hsrc Hreal | | ]. subst.
      apply (constructor_site_ok (facts_of_list L) T HL _ _ s);
        [ apply fol_constructor; exact Hg | exact Hs | exact Hsrc
        | exact Hreal ].
Qed.

(* The fields given poison, from the facts related by a renaming. *)
Lemma constructor_sites_from_g (T : tables) (L1 L : list fact)
    (r : list (node * node)) (AP : node -> Prop) :
  tables_ok (facts_of_list L) T ->
  (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) AP (rename_fact r g) L)
  -> constructor_sites_met (fun _ => false) (facts_of_list L) T
       (rename_facts r (facts_of_list L1))
     = true.
Proof.
  intros HL Hok. apply forallb_forall.
  intros [[x rel] y] Hin. cbn [rename_facts f_constructor] in Hin.
  apply in_map_iff in Hin as ([[b rel'] f0] & Heq & Hin).
  injection Heq as <- <- <-. apply fol_constructor in Hin.
  destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
    in *.
  - apply orb_true_iff. left. apply inb_true, fol_constructor. exact H.
  - apply orb_true_iff. right.
    inversion Hp as [ | | b' fl s Hs Hsrc Hreal | | ]. subst.
    apply (constructor_site_ok_g (facts_of_list L) T HL _ _ s);
      [ apply fol_constructor; exact Hg | exact Hs | exact Hsrc
      | exact Hreal ].
Qed.

Lemma constructor_sites_from (T : tables) (L1 L : list fact)
    (r : list (node * node)) (AP : node -> Prop) :
  FlambdaReaperLeastSpec.least_solution (fun _ => false) (facts_of_list L) T
  -> (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) AP (rename_fact r g) L)
  -> constructor_sites_met (fun _ => false) (facts_of_list L) T
       (rename_facts r (facts_of_list L1))
     = true.
Proof.
  intros HL.
  exact (constructor_sites_from_g T L1 L r AP
           (least_tables_ok (facts_of_list L) T HL)).
Qed.

(* Where no argument is given poison, the arguments of the first rebuilt
   unit, renamed, are the unit's, and the conditions of
   [poison_sites_met] hold. *)
Lemma sites_met_from_g (T : tables) (L1 L : list fact)
    (r : list (node * node)) :
  tables_ok (facts_of_list L) T ->
  (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) (fun _ => False)
       (rename_fact r g) L)
  -> poison_sites_met (fun _ => false) (facts_of_list L) T
       (rename_facts r (facts_of_list L1))
     = true.
Proof.
  intros HL Hok. unfold poison_sites_met. apply andb_true_iff. split.
  - exact (constructor_sites_from_g T L1 L r (fun _ => False) HL Hok).
  - apply forallb_forall. intros [[x i] y] Hin.
    cbn [rename_facts f_argument] in Hin.
    apply in_map_iff in Hin as ([[f0 i'] w] & Heq & Hin).
    injection Heq as <- <- <-. apply fol_argument in Hin.
    destruct (Hok _ Hin) as [H | (g & Hg & Hp)]; cbn [rename_fact map_fact]
      in *.
    + apply orb_true_iff. left. apply inb_true, fol_argument. exact H.
    + exfalso. inversion Hp as [ | | | s i'' w' HA | ]. exact HA.
Qed.

Lemma sites_met_from (T : tables) (L1 L : list fact)
    (r : list (node * node)) :
  FlambdaReaperLeastSpec.least_solution (fun _ => false) (facts_of_list L) T
  -> (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) (fun _ => False)
       (rename_fact r g) L)
  -> poison_sites_met (fun _ => false) (facts_of_list L) T
       (rename_facts r (facts_of_list L1))
     = true.
Proof.
  intros HL.
  exact (sites_met_from_g T L1 L r (least_tables_ok (facts_of_list L) T HL)).
Qed.

(* The statement [plain_analysis_within_statement] of
   FlambdaReaperUnboxingRefinesWithin5Spec.v. *)
Theorem plain_analysis_within_sim (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
  = true ->
  FlambdaReaperLeastSpec.least_solution (fun _ => false)
    (traverse_unit flag u e) T ->
  unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hco HL Hup.
  destruct (plain_unit_facts flag (fun _ => false) u e T cannot_change pdc
              (fun _ => False)
              (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (fun en ap H =>
                 eq_ind_r
                   (fun l => Forall2 (arg_le (fun _ => False)) l (ap_args ap))
                   (forall2_arg_le_refl (fun _ => False) (ap_args ap))
                   (rebuild_arguments_kept _ _ en ap H))
              Hco Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1. rewrite HF in HL, Hup |- *.
  apply (FlambdaReaperUnboxingRefinesWithin4Proofs.within_poison_analysis_within
           (fun _ => false) r (facts_of_list L1) (facts_of_list L) T Hup).
  - exact (facts_within_eq (fun _ => false) T _ L1 L r (fun _ => False) eq_refl
             (FlambdaReaperSolutionProofs.check_closed_sound _ _ T (proj1 HL))
             Hok).
  - exact (sites_met_from T L1 L r HL Hok).
Qed.

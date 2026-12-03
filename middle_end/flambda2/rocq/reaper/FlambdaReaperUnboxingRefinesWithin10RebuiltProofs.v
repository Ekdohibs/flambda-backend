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

(* The relation of the two runs of the traversal of
   FlambdaReaperUnboxingRefinesWithin8SimProofs.v, with a condition per
   argument ([AP] a condition on nodes, as in
   FlambdaReaperUnboxingRefinesWithin10PoisProofs.v), and the calls of the
   unit asked a condition [Pc] that the arguments of the calls of the
   first rebuilt unit may read. Nothing here needs review.

   A copy of FlambdaReaperUnboxingRefinesWithin8SimProofs.v over the
   relation of FlambdaReaperUnboxingRefinesWithin10PoisProofs.v and the
   induction of FlambdaReaperUnboxingRefinesWithin10SimProofs.v: the
   hypothesis on the arguments ([Hargs]) takes [Pc] of the call of the
   unit, which the induction carries through the terms of the unit
   ([calls_ok Pc]), the bodies of its code included; the renaming takes
   made nodes to made nodes ([vals_made]). *)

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
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs.
Import ListNotations.

(* The call that the rebuild of the class gives a call
   ([rebuild_apply_plain] of FlambdaReaperUnboxingRefinesWithin5SimProofs.v).
   *)
Definition rebuilt_apply (F : facts) (sol : solution) (pdc : bool)
    (ucids : list code_id) (en : rebuild_env) (ap : apply_expr)
    : apply_expr :=
  {| ap_callee := ap_callee ap;
     ap_call_kind := rewrite_call_kind F sol pdc ucids ap;
     ap_args := rebuild_arguments F sol en ap;
     ap_continuation := ap_continuation ap;
     ap_exn_continuation := ap_exn_continuation ap;
     ap_exn_extra_args := rebuild_exn_extra_args sol en ap;
     ap_args_arity := ap_args_arity ap;
     ap_return_arity := ap_return_arity ap |}.

Lemma length_mask_arguments (en : rebuild_env) (mask : list bool)
    (args : list simple) :
  length (mask_arguments en mask args) = length args.
Proof.
  revert mask. induction args as [ | a args IH]; intros mask;
    [ reflexivity | ].
  destruct mask as [ | keep mask]; cbn [mask_arguments length];
    f_equal; apply IH.
Qed.

(* [args_kept] of a call rebuilt is that of the call. *)
Lemma args_kept_rebuilt (F : facts) (sol : solution) (pdc : bool)
    (pres : should_preserve_direct_calls) (ucids prepared : list code_id)
    (en : rebuild_env) (ap : apply_expr) :
  call_kind_kept sol pres ucids prepared
    (rewrite_call_kind F sol pdc ucids ap) (ap_call_kind ap) = true ->
  args_kept F sol (rebuilt_apply F sol pdc ucids en ap) = true ->
  args_kept F sol ap = true.
Proof.
  intros Hck H.
  assert (Hl : length (rebuild_arguments F sol en ap) = length (ap_args ap)).
  { unfold rebuild_arguments. destruct (ap_callee ap);
      [ apply length_mask_arguments | apply length_mask_arguments
      | apply length_map ]. }
  unfold args_kept, rebuilt_apply in *.
  cbn [ap_callee ap_call_kind ap_args ap_args_arity] in H.
  unfold arguments_used_by_known_arity_call in *. rewrite Hl in H.
  destruct (ap_callee ap); [ | | discriminate H ];
    destruct (rewrite_call_kind F sol pdc ucids ap), (ap_call_kind ap);
    cbn [call_kind_kept] in Hck; try discriminate Hck; exact H.
Qed.

Section InductionRb.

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
(* The condition of the calls of the unit. *)
Variable Pc : apply_expr -> bool.

(* The reader of a node with a use through an accessor has one (the
   tables are closed). *)
Hypothesis Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
  s_has_usage sol x = true -> s_has_usage sol s = true.
(* A code id that the class allows a call or a closure to name is one
   that both runs prepare, or neither. *)
Hypothesis Hcode : ∀ id, apply_code_ok sol prepared id = true ->
  code_ok cds1 cds id.
(* The arguments of a call of the terms, rebuilt. *)
Hypothesis Hargs : ∀ en ap,
  Pc ap = true ->
  call_kind_kept sol pres ucids prepared
    (rewrite_call_kind F sol pdc ucids ap) (ap_call_kind ap) = true ->
  args_cond (rebuilt_apply F sol pdc ucids en ap) = true ->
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
Definition step_expr_rb (e : expr) : Prop :=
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
    calls_ok args_cond (rb en e) = true ->
    calls_ok Pc e = true ->
    ∃ r', stepped r a1 r' (traverse env1 (rb en e) a1) (traverse env e a).

Definition step_handler_rb (h : continuation_handler) : Prop :=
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
    handler_calls_ok args_cond (rh en dead_check mask h) = true ->
    handler_calls_ok Pc h = true ->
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

Lemma step_traverse_rb :
  (∀ e, plain_expr e = true -> step_expr_rb e)
  ∧ (∀ h, plain_handler h = true -> step_handler_rb h).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> step_expr_rb e)
           (fun h => plain_handler h = true -> step_handler_rb h)).
  - (* Let *)
    intros x kind d body IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco Hpc.
    cbn [calls_ok] in Hpc.
    cbn [plain_expr] in Hp.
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
        in Henv, Hco |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r. apply (stepped_alone r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- rewrite ?Edead, ?Eused in Hco. cbn [calls_ok] in Hco.
           cbn [traverse free_continuations_of_expr] in Henv |- *.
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
                       Hpres Hucids Hinc Hco Hpc) as (r' & S).
           exists r'. eapply stepped_trans; [ | exact S ].
           apply stepped_same; [ exact Hs1 | exact Hk1 ].
        -- rewrite ?Edead, ?Eused in Hco. cbn [calls_ok] in Hco.
           destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r a1
                       (traverse_named env x _ a) eq_refl Hpl
                       (sim_grow _ _ _ _ _ _ _ _ Hs
                          (grows_traverse_named _ _ _ _))
                       Henv Hpres Hucids Hinc Hco Hpc) as (r' & S).
           exists r'. exact S.
    + rewrite (rebuild_let_other en x kind d body Hpr Hnc Hns)
        in Henv, Hco |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r. apply (stepped_alone r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- rewrite ?Edead, ?Eused in Hco. cbn [calls_ok] in Hco.
           cbn [traverse free_continuations_of_expr] in Henv |- *.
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
                       Hpres Hucids Hinc Hco Hpc) as (r' & S).
           exists r'. eapply stepped_trans; [ | exact S ].
           apply stepped_same; [ exact Hs1 | exact Hk1 ].
        -- rewrite ?Edead, ?Eused in Hco. cbn [calls_ok] in Hco.
           destruct (IH Hb (bind_variables en [(x, kind)]) env1 env r a1
                       (traverse_named env x d a) eq_refl Hpl
                       (sim_grow _ _ _ _ _ _ _ _ Hs
                          (grows_traverse_named _ _ _ _))
                       Henv Hpres Hucids Hinc Hco Hpc) as (r' & S).
           exists r'. exact S.
  - (* Let_static *)
    intros bindings body _ _ Hp. discriminate Hp.
  - (* Let_cont_non_recursive *)
    intros k h body IHh IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco Hpc.
    cbn [calls_ok] in Hpc. apply andb_true_iff in Hpc as [Hpch Hpc].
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
            else rb en_b body) in Henv, Hco |- *.
    set (b := traverse_handler env (Handler params md hb) a) in *.
    set (c := exn_handler_deps env (Handler params md hb) b) in *.
    set (env_b := add_cont env k (handler_params (Handler params md hb))) in *.
    assert (Gh : grows a b) by (apply (proj2 grows_traverse); exact Hh).
    assert (Ge : grows b c) by apply grows_exn_handler.
    assert (Gb : grows c (traverse env_b body c))
      by (apply (proj1 grows_traverse); exact Hb).
    destruct (among k (free_continuations_of_expr (rb en_b body))) eqn:Ek.
    + rewrite ?Ek in Hco. cbn [calls_ok] in Hco.
      apply andb_true_iff in Hco as [Hcoh Hco].
      cbn [traverse free_continuations_of_expr] in Henv |- *.
      destruct (IHh Hh en true mask env1 env r a1 a Hpr Hph Hs) as (r1 & S1).
      { eapply env_rel_incl; [ | exact Henv ].
        intros c0 Hc0. apply in_or_app. left. exact Hc0. }
      { exact Hpres. }
      { exact Hucids. }
      { eapply incl_tran; [ | exact Hinc ]. apply grows_facts.
        eapply grows_trans; [ exact Ge | exact Gb ]. }
      { exact Hcoh. }
      { exact Hpch. }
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
                  eq_refl Hpb Hs2 Henv_b Hpres Hucids Hinc Hco Hpc)
        as (r3 & S3).
      exists r3. eapply stepped_trans; [ | exact S3 ].
      split; [ exact Hs2 | split; [ exact He1 | lia ] ].
    + rewrite ?Ek in Hco.
      assert (Hs' : sim r a1 c).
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
               Hinc Hco Hpc).
  - (* Let_cont_recursive *)
    intros handlers body IHh IH Hp en env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco Hpc.
    cbn [calls_ok] in Hpc. apply andb_true_iff in Hpc as [Hpchs Hpc].
    rewrite forallb_forall in Hpchs.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hphs Hpb].
    rewrite forallb_forall in Hhs, Hphs.
    set (ms := map (fun '(k, h) => (k, handler_mask sol false h)) handlers)
      in *.
    set (en' := bind_continuations en ms).
    set (G := fun h => rh en' false (handler_mask sol false h) h).
    change (rb en (Let_cont_recursive handlers body))
      with (Let_cont_recursive (map (fun '(k, h) => (k, G h)) handlers)
              (rb en' body)) in Henv, Hco |- *.
    cbn [calls_ok] in Hco. apply andb_true_iff in Hco as [Hcohs Hco].
    rewrite forallb_forall in Hcohs.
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
      * exact (Hcohs (k, G h)
                 (in_map (fun '(k, h) => (k, G h)) handlers (k, h) H)).
      * exact (Hpchs (k, h) H).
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
      * exact Hpc.
      * exists r2. eapply stepped_trans; [ exact S1 | exact S2 ].
  - (* Apply *)
    intros ap _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc Hco Hpc.
    cbn [calls_ok] in Hpc.
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hkept Hck].
    destruct (rebuild_apply_plain en ap Hkept) as [E | E];
      rewrite E in Henv, Hco |- *; cbn [traverse] in Hinc |- *.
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
      * cbn [calls_ok] in Hco. exact (Hargs en ap Hpc Hck Hco).
      * rewrite Hpres, Hucids. apply call_kind_kept_rel. exact Hck.
  - (* Apply_cont *)
    intros ac _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc _ _.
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
    intros s arms _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc _
      _.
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
    intros _ en env1 env r a1 a _ _ Hs _ _ _ _ _ _. cbn [traverse].
    exists r. apply stepped_refl. exact Hs.
  - (* Handler *)
    intros params md hb IH Hp en dc mask env1 env r a1 a Hpr Hpl Hs Henv Hpres
      Hucids Hinc Hco Hpc.
    cbn [handler_calls_ok] in Hpc.
    cbn [plain_handler] in Hp. cbn [plain_rebuild_handler] in Hpl.
    cbn [rebuild_handler traverse_handler free_continuations_of_handler]
      in Henv, Hinc |- *.
    cbn [rebuild_handler handler_calls_ok] in Hco.
    destruct (dc && existsb _ _) eqn:Edc.
    + exists r. apply (stepped_alone r a1 a); [ exact Hs | ].
      exact (proj1 grows_traverse hb Hp env a).
    + rewrite ?Edc in Hco.
      exact (IH Hp (bind_variables en _) env1 env r a1 a eq_refl Hpl Hs Henv
               Hpres Hucids Hinc Hco Hpc).
Qed.

End InductionRb.

Section BindingsRb.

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
(* The condition of the calls of the unit. *)
Variable Pc : apply_expr -> bool.

Hypothesis Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
  s_has_usage sol x = true -> s_has_usage sol s = true.
Hypothesis Hcode : ∀ id, apply_code_ok sol prepared id = true ->
  code_ok cds1 cds id.
Hypothesis Hargs : ∀ en ap,
  Pc ap = true ->
  call_kind_kept sol pres ucids prepared
    (rewrite_call_kind F sol pdc ucids ap) (ap_call_kind ap) = true ->
  args_cond (rebuilt_apply F sol pdc ucids en ap) = true ->
  Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap).

Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

Lemma step_traverse_code_rb (env1 env : traverse_env) (r : list (node * node))
    (a1 a : acc) (id : code_id) (c : code) :
  plain_expr (code_body c) = true ->
  plain_rebuild_expr F sol pdc pres ucids prepared [] (code_body c) = true ->
  sim r a1 a -> cds_rel r (acc_next a1) cds1 cds -> lookup id cds1 <> None ->
  envs_ok pres ucids env1 env ->
  incl (acc_facts (traverse_code env id c a)) Lfin ->
  calls_ok args_cond (code_body (rebuild_code F sol pdc ucids ff None id c))
  = true ->
  calls_ok Pc (code_body c) = true ->
  ∃ r', stepped r a1 r'
          (traverse_code env1 id (rebuild_code F sol pdc ucids ff None id c) a1)
          (traverse_code env id c a).
Proof.
  intros Hpl Hpr Hs Hcds Hid (Ep & Ep' & Es & Eu & Eu') Hinc Hco Hpc.
  destruct c as [params mc ret exn md body].
  cbn [code_body rebuild_code traverse_code] in Hpl, Hpr, Hinc, Hco, Hpc
    |- *.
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
  destruct (existsb _ _) eqn:Ex.
  - cbn [traverse]. exists r. apply stepped_same; [ | cbn; lia ].
    eapply sim_grow; [ exact Hs1 | ]. exact (proj1 grows_traverse body Hpl _ _).
  - rewrite ?Ex in Hco.
    destruct (proj1 (step_traverse_rb F sol pdc pres ucids prepared ff cds1
                       cds Lfin AP args_cond Pc Hacc Hcode Hargs) body Hpl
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
    + exact Hpc.
    + exists r'. exact S.
Qed.

Lemma step_traverse_bindings_rb (env1 env : traverse_env)
    (bs : list static_binding) :
  ∀ (r : list (node * node)) (a1 a : acc),
    sim r a1 a -> cds_rel r (acc_next a1) cds1 cds ->
    forallb plain_binding bs = true ->
    (∀ id c, Bind_code id c ∈ bs ->
       plain_rebuild_expr F sol pdc pres ucids prepared [] (code_body c)
       = true) ->
    (∀ id c, Bind_code id c ∈ bs -> is_code_id_used sol id = true ->
       lookup id cds1 <> None) ->
    (∀ id c, Bind_code id c ∈ bs -> is_code_id_used sol id = true ->
       calls_ok args_cond
         (code_body (rebuild_code F sol pdc ucids ff None id c)) = true) ->
    (∀ id c, Bind_code id c ∈ bs -> calls_ok Pc (code_body c) = true) ->
    envs_ok pres ucids env1 env ->
    incl (acc_facts (List.fold_left (fun a b => traverse_binding env b a)
                       bs a)) Lfin ->
    ∃ r', stepped r a1 r'
            (List.fold_left (fun a b => traverse_binding env1 b a)
               (map (rbind F sol pdc ucids ff) bs) a1)
            (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  induction bs as [ | b bs IH];
    intros r a1 a Hs Hcds Hpl Hpr Hused Hcob Hpc Henv Hinc.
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
              is_code_id_used sol id = true ->
              calls_ok args_cond
                (code_body (rebuild_code F sol pdc ucids ff None id c))
              = true)
      by (intros id c H; apply (Hcob id c); right; exact H).
    assert (Hpc' : ∀ id c, Bind_code id c ∈ bs ->
              calls_ok Pc (code_body c) = true)
      by (intros id c H; apply (Hpc id c); right; exact H).
    destruct b as [id c | id | s const]; cbn in Hb; try discriminate Hb.
    + cbn [rbind]. destruct (is_code_id_used sol id) eqn:Eu.
      * cbn [traverse_binding] in Hinc |- *.
        destruct (step_traverse_code_rb env1 env r a1 a id c Hb
                    (Hpr id c (or_introl eq_refl)) Hs Hcds
                    (Hused id c (or_introl eq_refl) Eu) Henv)
          as (r1 & (Hs1 & He1 & Hk1)).
        { eapply incl_tran; [ apply grows_facts, Hrest | exact Hinc ]. }
        { exact (Hcob id c (or_introl eq_refl) Eu). }
        { exact (Hpc id c (or_introl eq_refl)). }
        destruct (IH r1 _ _ Hs1 (cds_rel_ext _ _ _ _ _ _ He1 Hk1 Hcds) Hpl
                    Hpr' Hused' Hcob' Hpc' Henv Hinc) as (r2 & S2).
        exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
      * cbn [traverse_binding] in Hinc |- *.
        exact (IH r a1 _ (sim_grow _ _ _ _ _ _ _ _ Hs
                            (grows_traverse_code env id c a Hb))
                 Hcds Hpl Hpr' Hused' Hcob' Hpc' Henv Hinc).
    + cbn [rbind traverse_binding] in Hinc |- *.
      exact (IH r a1 a Hs Hcds Hpl Hpr' Hused' Hcob' Hpc' Henv Hinc).
Qed.

End BindingsRb.


(* The traversal of the term after the code, and the end of the unit. *)
Lemma step_body_end_rb (F : facts) (sol : solution) (pdc : bool)
    (pres : should_preserve_direct_calls) (ucids prepared : list code_id)
    (ff : positive) (cds1 cds : finite_map code_dep) (Lfin : list fact)
    (AP : node -> Prop) (args_cond Pc : apply_expr -> bool)
    (Hacc : ∀ x f s, Fact_accessor x f s ∈ Lfin ->
              s_has_usage sol x = true -> s_has_usage sol s = true)
    (Hcode : ∀ id, apply_code_ok sol prepared id = true ->
               code_ok cds1 cds id)
    (Hargs : ∀ en ap,
       Pc ap = true ->
       call_kind_kept sol pres ucids prepared
         (rewrite_call_kind F sol pdc ucids ap) (ap_call_kind ap) = true ->
       args_cond (rebuilt_apply F sol pdc ucids en ap) = true ->
       Forall2 (arg_le AP) (rebuild_arguments F sol en ap) (ap_args ap))
    (env1 env : traverse_env) (body : expr) (en : rebuild_env)
    (r : list (node * node)) (b1 b : acc) (syms : list symbol)
    (ke kr : continuation) :
  plain_expr body = true -> env_projections en = [] -> rconts en = [] ->
  plain_rebuild_expr F sol pdc pres ucids prepared [] body = true ->
  calls_ok args_cond (rebuild_expr F sol pdc ucids ff None en body) = true ->
  calls_ok Pc body = true ->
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
  intros Hb Hpr Hen Hplr Hco Hpc Hs Hcds He Hk E1 E0 Ec Henvs ->.
  destruct Henvs as (Ep & Ep' & Es & Eu & Eu').
  destruct (proj1 (step_traverse_rb F sol pdc pres ucids prepared ff cds1 cds _
                     AP args_cond Pc Hacc Hcode Hargs) body Hb en env1 env r b1
                b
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
  - exact Hpc.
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

(* [plain_unit_facts] with the condition on the arguments asked only of
   the calls of the first rebuilt unit. *)
Theorem plain_unit_facts_rebuilt (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (pdc : bool) (AP : node -> Prop)
    (args_cond Pc : apply_expr -> bool) :
  (∀ en ap,
     Pc ap = true ->
     call_kind_kept (solution_of_tables T) (should_preserve_of_flag flag)
       (static_names code_ids_bound e) (unit_code_ids_prepared e)
       (rewrite_call_kind (traverse_unit flag u e) (solution_of_tables T) pdc
          (static_names code_ids_bound e) ap)
       (ap_call_kind ap) = true ->
     args_cond
       (rebuilt_apply (traverse_unit flag u e) (solution_of_tables T) pdc
          (static_names code_ids_bound e) en ap) = true ->
     Forall2 (arg_le AP)
       (rebuild_arguments (traverse_unit flag u e) (solution_of_tables T) en
          ap)
       (ap_args ap)) ->
  unit_calls_ok args_cond (first_rebuild flag u e T cannot_change pdc)
  = true ->
  unit_calls_ok Pc e = true ->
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
    ∧ keys_made r ∧ vals_made r
    ∧ (∀ g, g ∈ L1 -> fact_ok (solution_of_tables T) AP (rename_fact r g) L).
Proof.
  intros Hargs Hco Hpc Hpu Hcc Hpr Hcl.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  rewrite E1 in Hco |- *. unfold rebuild_unit in Hco |- *.
  set (F := traverse_unit flag u e) in *.
  set (sol := solution_of_tables T) in *.
  set (ucids := static_names code_ids_bound e) in *.
  set (ff := fresh_name (names_of e)) in *.
  set (pres := should_preserve_of_flag flag) in *.
  set (prepared := unit_code_ids_prepared e).
  set (e1 := rebuild_expr F sol pdc ucids ff None empty_env e) in *.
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
    - subst e.
      cbn [unit_calls_ok] in Hpc. apply andb_true_iff in Hpc as [Hpcs Hpcb].
      rewrite forallb_forall in Hpcs.
      assert (Hpcbs : ∀ id c, Bind_code id c ∈ bs ->
                calls_ok Pc (code_body c) = true)
        by (intros id c Hin; exact (Hpcs _ Hin)).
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
      rewrite Ee1 in Hco. cbn [unit_calls_ok] in Hco.
      apply andb_true_iff in Hco as [Hcobs Hcob].
      rewrite forallb_forall in Hcobs.
      assert (Hcob' : ∀ id c, Bind_code id c ∈ bs ->
                is_code_id_used sol id = true ->
                calls_ok args_cond
                  (code_body (rebuild_code F sol pdc ucids ff None id c))
                = true).
      { intros id c Hc Hu.
        specialize (Hcobs _ (in_map (rbind F sol pdc ucids ff) bs _ Hc)).
        cbn [rbind] in Hcobs. rewrite Hu in Hcobs. exact Hcobs. }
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
      destruct (step_traverse_bindings_rb F sol pdc pres ucids prepared ff
                  cds1 cds (acc_facts A) AP args_cond Pc Hacc Hcode Hargs env1
                  env bs r1 P1' P0 (proj1 S1) Hcds1 Hpb Hprb Hused Hcob' Hpcbs
                  Henvs)
        as (r2 & S2).
      { unfold A. fold env. cbn [traverse].
        rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)). fold P0.
        eapply incl_tran; [ | apply grows_facts, grows_unit_end ].
        apply grows_facts. apply (proj1 grows_traverse). exact Hb. }
      fold B1 B0 in S2.
      destruct S1 as (_ & He1 & Hk1). destruct S2 as (Hs2 & He2 & Hk2).
      destruct (step_body_end_rb F sol pdc pres ucids prepared ff cds1 cds
                  (acc_facts A) AP args_cond Pc Hacc Hcode Hargs env1 env body
                  (bind_variables empty_env []) r2 B1 B0 syms (unit_exn u)
                  (unit_return u) Hb eq_refl eq_refl Hprb0 Hcob Hpcb Hs2)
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
      destruct (step_body_end_rb F sol pdc pres ucids prepared ff [] []
                  (acc_facts A) AP args_cond Pc Hacc (fun id _ H => H) Hargs
                  (unit_env flag u e1) (unit_env flag u e) e empty_env []
                  start_acc start_acc syms (unit_exn u) (unit_return u)
                  Hplain eq_refl eq_refl) as (r & Hs).
      + rewrite (plain_rebuild_term F sol pdc pres e Hplain) in Hpr.
        exact Hpr.
      + rewrite (unit_calls_ok_term args_cond e1 P1) in Hco.
        exact Hco.
      + rewrite (unit_calls_ok_term Pc e Hplain) in Hpc. exact Hpc.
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
  - split; [ exact (sim_keys _ _ _ _ _ _ _ Hs) | ].
    split; [ exact (sim_vals _ _ _ _ _ _ _ Hs)
           | exact (sim_facts _ _ _ _ _ _ _ Hs) ].
Qed.

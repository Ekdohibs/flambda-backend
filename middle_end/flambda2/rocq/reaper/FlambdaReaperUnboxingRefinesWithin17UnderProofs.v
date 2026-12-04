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

(* The runs of two units from a continuation environment that binds the
   return continuation [r] of the unit to a handler of one value of kind
   [Value] ([ret_base] of
   FlambdaReaperUnboxingRefinesWithin16UnderProofs.v), with code that has
   no free continuation in place of closed code.

   FlambdaRunUnderSpec.v asks the code of the unit to be closed
   ([code_closed]): no free variable and no free continuation. Of that,
   its proofs read the continuations only: the body of code is run under
   the two continuations of the call, so a body whose free continuations
   are its return and exception continuations is related to itself
   whatever the continuation environment binds. [code_kclosed] is
   [code_closed] without the variables; the relation of
   FlambdaRunUnderProofs.v is copied here with it ([kunder],
   [kstate_under]), and so are the lemmas of
   FlambdaReaperUnboxingRefinesWithin16UnderProofs.v that read it. The
   rebuilds keep [code_kclosed]
   (FlambdaReaperUnboxingRefinesWithin17ClosedProofs.v); that they keep
   [code_closed] is not a property of the term alone: a variable that the
   rebuild keeps as it is (the callee of a call, an argument kept) is one
   whose binder it keeps only where the analysis gives it a use.

   [refines_observably_of_under]: where a source [e] is refined up to
   observation by [p], and exits by [r] with one value of kind [Value]
   only, refinement of [p] by [q] from [ret_base] gives refinement of [e]
   by [q] up to observation. Unlike
   FlambdaReaperUnboxingRefinesWithin16UnderProofs.refines_of_under, it
   asks nothing of the exits of [p]: an exit of [p] by [r] with other
   values is one where [e] goes wrong. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlOption OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel FlambdaMapSpec
  FlambdaMapProofs FlambdaValueSpec FlambdaBindersSpec FlambdaBindersProofs
  FlambdaSemanticsSpec FlambdaSemanticsProofs FlambdaScopeProofs
  FlambdaExitWorldSpec FlambdaRunUnderSpec FlambdaRunUnderProofs
  FlambdaReaperGraphSpec FlambdaReaperUnboxing FlambdaReaperRebuildSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperRebuildProofs FlambdaReaperPartialGroupsProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperUnboxingRefinesWithin16UnderProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W16U.
  Import FlambdaReaperUnboxingRefinesWithin16UnderProofs.
  Abbreviation ret_ac := ret_ac (only parsing).
  Abbreviation ret_closure := ret_closure (only parsing).
  Abbreviation ret_base := ret_base (only parsing).
  Abbreviation ret_ok := ret_ok (only parsing).
  Abbreviation alone := alone (only parsing).
  Abbreviation under := under (only parsing).
  Abbreviation ret_apply_cases := ret_apply_cases (only parsing).
  Abbreviation ret_apply_ok := ret_apply_ok (only parsing).
  Abbreviation resolve_ret_base := resolve_ret_base (only parsing).
  Abbreviation run_exit_last := run_exit_last (only parsing).
  Abbreviation run_step_succ := run_step_succ (only parsing).
  Abbreviation run_ended_agree := run_ended_agree (only parsing).
End W16U.

(* ======================================================================== *)
(* Code with no free continuation                                           *)
(* ======================================================================== *)

(* [code_closed] of FlambdaBindersSpec.v, of the continuations only: every
   piece of code bound in the expression, at any depth, has no free
   continuation. *)
Fixpoint code_kclosed (e : expr) : bool :=
  match e with
  | Let _ _ _ body => code_kclosed body
  | Let_static bindings body =>
    forallb binding_code_kclosed bindings && code_kclosed body
  | Let_cont_non_recursive _ h body =>
    handler_code_kclosed h && code_kclosed body
  | Let_cont_recursive handlers body =>
    forallb (fun '(_, h) => handler_code_kclosed h) handlers
    && code_kclosed body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => true
  end
with handler_code_kclosed (h : continuation_handler) : bool :=
  match h with
  | Handler _ _ handler => code_kclosed handler
  end
with binding_code_kclosed (binding : static_binding) : bool :=
  match binding with
  | Bind_code _ c => code_is_kclosed c
  | Bind_deleted_code _ | Bind_symbol _ _ => true
  end
with code_is_kclosed (c : code) : bool :=
  match c with
  | Code _ _ _ _ _ body =>
    Keyed.is_empty (free_continuations_of_code c) && code_kclosed body
  end.

Definition code_all_kclosed (statics : static_env) : Prop :=
  Forall (fun binding => code_is_kclosed (snd binding) = true)
    (static_code statics).

Definition static_code_kclosed (statics : static_env) : Prop :=
  Forall (fun binding => code_is_kclosed (snd binding) = true)
    (static_code statics).

Lemma kclosed_code (c : code) :
  code_is_kclosed c = true ->
  FlambdaMapSpec.all_among (free_continuations_of_expr (code_body c))
    [code_return_continuation c; code_exn_continuation c]
  = true
  ∧ code_kclosed (code_body c) = true.
Proof.
  destruct c as [params my_closure ret exn metadata body]. simpl.
  rewrite without_empty, andb_true_iff. tauto.
Qed.

Lemma eval_static_bindings_kclosed (vars : env)
    (bindings : list static_binding) :
  ∀ statics statics' : static_env,
    forallb binding_code_kclosed bindings = true ->
    code_all_kclosed statics ->
    eval_static_bindings vars bindings statics = Some statics' ->
    code_all_kclosed statics'.
Proof.
  induction bindings as [ | binding bindings IH]; intros statics statics';
    simpl.
  - intros _ Hstatics [= <-]. exact Hstatics.
  - rewrite andb_true_iff. intros [Hbinding Hbindings] Hstatics.
    destruct binding as [id c | id | sym const]; simpl in Hbinding.
    + destruct (lookup id (static_code statics)); [ discriminate | ].
      apply (IH _ _ Hbindings).
      apply Forall_cons; [ exact Hbinding | exact Hstatics ].
    + exact (IH _ _ Hbindings Hstatics).
    + destruct (lookup sym (static_values statics)); [ discriminate | ].
      destruct (eval_static_const vars const) as [allocated | ]; simpl;
        [ | discriminate ].
      apply (IH _ _ Hbindings). exact Hstatics.
Qed.

Lemma lookup_code_kclosed (statics : static_env) (id : code_id) (c : code) :
  code_all_kclosed statics -> lookup id (static_code statics) = Some c ->
  code_is_kclosed c = true.
Proof.
  intros Hstatics Hlookup. apply lookup_in in Hlookup.
  unfold code_all_kclosed in Hstatics. rewrite Forall_forall in Hstatics.
  exact (Hstatics (id, c) Hlookup).
Qed.

(* Closed code has no free continuation. *)
Lemma code_closed_kclosed :
  (∀ e : expr, code_closed e = true -> code_kclosed e = true)
  ∧ (∀ h : continuation_handler,
       handler_code_closed h = true -> handler_code_kclosed h = true).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind;
    cbn [code_closed code_kclosed handler_code_closed handler_code_kclosed];
    try (intros; reflexivity).
  - intros x kind d body IH H. exact (IH H).
  - intros bindings body IHc IH H.
    apply andb_true_iff in H as [Hb H].
    rewrite (IH H), andb_true_r. rewrite forallb_forall in Hb |- *.
    intros b Hin. specialize (Hb b Hin).
    destruct b as [id c | id | s const]; cbn in Hb |- *; [ | reflexivity
                                                      | reflexivity ].
    destruct c as [params my_closure ret exn metadata cbody].
    cbn [code_is_closed] in Hb. cbn [code_is_kclosed].
    apply andb_true_iff in Hb as [[_ Hk]%andb_true_iff Hcb].
    rewrite Hk. exact (IHc id _ Hin Hcb).
  - intros k h body IHh IH H. apply andb_true_iff in H as [Hh H].
    rewrite (IHh Hh), (IH H). reflexivity.
  - intros handlers body IHh IH H. apply andb_true_iff in H as [Hh H].
    rewrite (IH H), andb_true_r. rewrite forallb_forall in Hh |- *.
    intros [k h] Hin. exact (IHh k h Hin (Hh _ Hin)).
  - intros params metadata handler IH H. exact (IH H).
Qed.

(* ======================================================================== *)
(* The relation of FlambdaRunUnderProofs.v, with [code_kclosed]             *)
(* ======================================================================== *)

Section KUnder.

Variable base : cont_env.

(* What a continuation of the unit on its own stands for, and what it
   stands for in the run from [base]. *)
Inductive kunder : cont_value -> cont_value -> Prop :=
  | KUnder_outer (k : continuation) : kunder (Outer k) (resolve k base)
  | KUnder_closure (h : continuation_handler) (vars : env)
      (conts conts' : cont_env)
      (recursive : list (continuation * continuation_handler)) :
    handler_code_kclosed h = true ->
    forallb (fun '(_, h') => handler_code_kclosed h') recursive = true ->
    (∀ k : continuation,
      among k
        (free_continuations_of_handler h ++ group_continuations recursive)
      = true ->
      among k (map fst recursive) = false ->
      kunder (resolve k conts) (resolve k conts')) ->
    kunder (Closure h vars conts recursive) (Closure h vars conts' recursive)
  | KUnder_extra_args (c c' : cont_value) (extra : list value) :
    kunder c c' -> kunder (Extra_args c extra) (Extra_args c' extra)
  | KUnder_over_application (remaining : list value)
      (remaining_arity return_arity : arity)
      (return_to return_to' exn_to exn_to' : cont_value) :
    kunder return_to return_to' ->
    kunder exn_to exn_to' ->
    kunder
      (Over_application remaining remaining_arity return_arity return_to
         exn_to)
      (Over_application remaining remaining_arity return_arity return_to'
         exn_to').

(* The two environments, at the free continuations of a term. *)
Definition kconts_under (e : expr) (conts conts' : cont_env) : Prop :=
  ∀ k : continuation,
    among k (free_continuations_of_expr e) = true ->
    kunder (resolve k conts) (resolve k conts').

(* A state of the unit on its own and the state of the run from [base].
   The code of the term and of the static environment is closed. *)
Definition kstate_under (s s' : state) : Prop :=
  same_but_conts s s'
  ∧ kconts_under (state_expr s) (state_conts s) (state_conts s')
  ∧ code_kclosed (state_expr s) = true
  ∧ code_all_kclosed (state_statics s).

(* What a step of the one comes to, and what the step of the other
   does: an exit of the unit on its own is, in the run from [base], the
   application of what [base] binds its continuation to. *)
Definition kresult_under (statics : static_env) (r r' : step_result)
    : Prop :=
  match r with
  | Step s => ∃ s' : state, r' = Step s' ∧ kstate_under s s'
  | Exit k vs hp rd => r' = apply_cont_value (resolve k base) vs statics hp rd
  | Undefined => r' = Undefined
  end.

Lemma kstate_under_intro (e : expr) (vars : env) (conts conts' : cont_env)
    (statics : static_env) (hp : heap) (rd : read_record) :
  kconts_under e conts conts' ->
  code_kclosed e = true ->
  code_all_kclosed statics ->
  kstate_under (State e vars conts statics hp rd)
    (State e vars conts' statics hp rd).
Proof.
  intros Hconts Hcode Hstatics.
  split; [ repeat split | ]. split; [ exact Hconts | ].
  split; [ exact Hcode | exact Hstatics ].
Qed.

Lemma kresult_under_step (statics : static_env) (e : expr) (vars : env)
    (conts conts' : cont_env) (statics' : static_env) (hp : heap)
      (rd : read_record) :
  kconts_under e conts conts' ->
  code_kclosed e = true ->
  code_all_kclosed statics' ->
  kresult_under statics (Step (State e vars conts statics' hp rd))
    (Step (State e vars conts' statics' hp rd)).
Proof.
  intros Hconts Hcode Hstatics. eexists. split; [ reflexivity | ].
  apply kstate_under_intro; assumption.
Qed.

Lemma with_extra_args_kunder (c c' : cont_value) (extra : list value) :
  kunder c c' -> kunder (with_extra_args c extra) (with_extra_args c' extra).
Proof.
  intros Hc. destruct extra; [ exact Hc | ]. apply KUnder_extra_args, Hc.
Qed.

(* The environments kunder which a closure runs its handler. *)
Lemma closure_conts_kunder (h : continuation_handler) (vars : env)
    (conts conts' : cont_env)
    (recursive : list (continuation * continuation_handler)) :
  forallb (fun '(_, h') => handler_code_kclosed h') recursive = true ->
  (∀ k : continuation,
    among k
      (free_continuations_of_handler h ++ group_continuations recursive)
    = true ->
    among k (map fst recursive) = false ->
    kunder (resolve k conts) (resolve k conts')) ->
  ∀ k : continuation,
    among k (free_continuations_of_handler h) = true ->
    kunder (resolve k (rec_closures recursive vars conts ++ conts))
      (resolve k (rec_closures recursive vars conts' ++ conts')).
Proof.
  intros Hrecursive Hconts k Hk. rewrite !resolve_rec_closures.
  destruct (lookup k recursive) as [h_k | ] eqn:Hlookup.
  - pose proof (lookup_in _ _ _ Hlookup) as Hin.
    apply KUnder_closure; [ | exact Hrecursive | ].
    + rewrite forallb_forall in Hrecursive. exact (Hrecursive (k, h_k) Hin).
    + intros k' Hk' Hfree. apply Hconts; [ | exact Hfree ].
      rewrite among_app in Hk' |- *. apply orb_true_iff. right.
      apply orb_true_iff in Hk'. destruct Hk' as [Hk' | Hk']; [ | exact Hk' ].
      exact (among_group recursive k h_k k' Hin Hk').
  - apply Hconts; [ | exact (lookup_none_among k recursive Hlookup) ].
    rewrite among_app, Hk. reflexivity.
Qed.

(* A full call of closed code. *)
Lemma call_code_kunder (closure : value) (called : code_id) (c : code)
    (vs : list value) (args_arity return_arity : arity)
    (return_to return_to' exn_to exn_to' : cont_value)
    (statics : static_env) (hp : heap) (rd : read_record) :
  code_all_kclosed statics ->
  lookup called (static_code statics) = Some c ->
  kunder return_to return_to' ->
  kunder exn_to exn_to' ->
  kresult_under statics
    (call_code closure c vs args_arity return_arity return_to exn_to statics
       hp rd)
    (call_code closure c vs args_arity return_arity return_to' exn_to'
       statics hp rd).
Proof.
  intros Hstatics Hc Hreturn Hexn.
  destruct (FlambdaSemanticsProofs.call_code_cases closure c vs args_arity
              return_arity statics hp rd)
    as [H | [callee_vars H]]; rewrite !H; [ exact eq_refl | ].
  destruct
    (kclosed_code c (lookup_code_kclosed statics called c Hstatics Hc))
    as [Hbody Hbody_closed].
  apply kresult_under_step; [ | exact Hbody_closed | exact Hstatics ].
  intros k Hk.
  pose proof (all_among_among _ _ k Hbody Hk) as Hamong.
  rewrite !among_cons in Hamong. change (among k []) with false in Hamong.
  destruct (Pos.eqb_spec k (code_return_continuation c)) as [-> | Hne].
  - rewrite !resolve_head. exact Hreturn.
  - rewrite !(resolve_other _ _ _ _ Hne).
    destruct (Pos.eqb_spec k (code_exn_continuation c)) as [-> | Hne'].
    + rewrite !resolve_head. exact Hexn.
    + discriminate Hamong.
Qed.

Lemma run_call_kunder (return_partial return_partial' : value -> step_result)
    (kind : call_kind) (shape : option call_shape) (return_arity : arity)
    (return_to return_to' exn_to exn_to' : cont_value)
    (statics : static_env) (hp : heap) (rd : read_record) :
  code_all_kclosed statics ->
  shape_calls statics kind shape ->
  kunder return_to return_to' ->
  kunder exn_to exn_to' ->
  (∀ partial : value,
    kresult_under statics (return_partial partial)
      (return_partial' partial)) ->
  kresult_under statics
    (run_call return_partial shape return_arity return_to exn_to statics hp rd)
    (run_call return_partial' shape return_arity return_to' exn_to' statics
       hp rd).
Proof.
  intros Hstatics Hcalls Hreturn Hexn Hpartial.
  destruct shape
    as [[closure c vs args_arity
        | closure c vs remaining args_arity remaining_arity | partial] | ];
    simpl in Hcalls; cbn [run_call].
  - destruct Hcalls as (called & slots & _ & Hc & _).
    exact (call_code_kunder closure called c vs _ _ _ _ _ _ statics hp rd
             Hstatics Hc Hreturn Hexn).
  - destruct Hcalls as (called & slots & _ & Hc & _).
    apply (call_code_kunder closure called c vs _ _ _ _ _ _ statics hp rd
             Hstatics Hc);
      [ apply KUnder_over_application; assumption | exact Hexn ].
  - apply Hpartial.
  - exact eq_refl.
Qed.

(* Applying two continuations so related. *)
Lemma apply_cont_value_kunder (c c' : cont_value) :
  kunder c c' ->
  ∀ (vs : list value) (statics : static_env) (hp : heap) (rd : read_record),
    code_all_kclosed statics ->
    kresult_under statics (apply_cont_value c vs statics hp rd)
      (apply_cont_value c' vs statics hp rd).
Proof.
  induction 1
    as [ k
       | [params metadata handler] vars conts conts' recursive Hh Hrecursive
           Hconts _
       | c c' extra _ IH
       | remaining remaining_arity return_arity return_to return_to' exn_to
           exn_to' Hreturn IHreturn Hexn _ ];
    intros vs statics hp rd Hstatics.
  - exact eq_refl.
  - cbn [apply_cont_value].
    destruct (kinds_eqb (map kind_of_value vs) (hm_params_kinds metadata));
      [ | exact eq_refl ].
    destruct (values_of_subkinds _ vs (hm_params_subkinds metadata));
      [ | exact eq_refl ].
    destruct (bind_params params vs vars) as [handler_vars | ];
      [ | exact eq_refl ].
    apply kresult_under_step; [ | exact Hh | exact Hstatics ].
    exact (closure_conts_kunder _ vars conts conts' recursive Hrecursive
             Hconts).
  - cbn [apply_cont_value]. apply IH. exact Hstatics.
  - rewrite !apply_cont_value_over_application.
    destruct vs as [ | v [ | v' vs]]; [ exact eq_refl | | exact eq_refl ].
    unfold call_function.
    apply (run_call_kunder _ _ Indirect_unknown_arity); try assumption.
    + apply shape_of_call_calls.
    + intros partial. apply IHreturn. exact Hstatics.
Qed.

(* A step of the two states. *)
Lemma step_kunder (s s' : state) :
  kstate_under s s' -> kresult_under (state_statics s) (step s) (step s').
Proof.
  destruct s as [e vars conts statics hp rd],
    s' as [e' vars' conts' statics' hp' rd'].
  intros ((He & Hvars & Hstatics_eq & Hhp & Hrd) & Hconts & Hcode & Hstatics).
  simpl in He, Hvars, Hstatics_eq, Hhp, Hrd. subst e' vars' statics' hp' rd'.
  simpl state_expr in *. simpl state_conts in *. simpl state_statics in *.
  destruct e
    as [ x kind d body | bindings body | k h body | handlers body | ap | ac
       | scrutinee arms | ].
  - (* Let *)
    rewrite !step_let_exec.
    destruct (exec_named statics hp rd vars d) as [[[v hp'] rd'] | ];
      [ | exact eq_refl ].
    destruct (kind_eqb (kind_of_value v) kind); [ | exact eq_refl ].
    apply kresult_under_step; [ exact Hconts | exact Hcode | exact Hstatics ].
  - (* Let_static *)
    rewrite !step_let_static.
    destruct (eval_static_bindings vars bindings statics) as [statics' | ]
      eqn:Hbindings; [ | exact eq_refl ].
    simpl in Hcode. apply andb_true_iff in Hcode.
    destruct Hcode as [Hbindings_closed Hbody_closed].
    apply kresult_under_step; [ | exact Hbody_closed | ].
    + intros k Hk. apply Hconts. apply among_let_static, Hk.
    + exact (eval_static_bindings_kclosed vars bindings statics statics'
               Hbindings_closed Hstatics Hbindings).
  - (* Let_cont_non_recursive *)
    rewrite !step_let_cont_non_recursive.
    simpl in Hcode. apply andb_true_iff in Hcode.
    destruct Hcode as [Hh_closed Hbody_closed].
    apply kresult_under_step; [ | exact Hbody_closed | exact Hstatics ].
    intros k' Hk'.
    destruct (Pos.eqb_spec k' k) as [-> | Hne].
    + rewrite !resolve_head.
      apply KUnder_closure; [ exact Hh_closed | reflexivity | ].
      intros k'' Hk'' _. apply Hconts. rewrite among_let_cont.
      rewrite among_app in Hk''. change (among k'' []) with false in Hk''.
      rewrite orb_false_r in Hk''. rewrite Hk''. reflexivity.
    + rewrite !(resolve_other _ _ _ _ Hne). apply Hconts.
      rewrite among_let_cont, Hk'. apply Pos.eqb_neq in Hne. rewrite Hne.
      apply orb_true_r.
  - (* Let_cont_recursive *)
    rewrite !step_let_cont_recursive.
    destruct (handlers_bind_statics handlers); [ exact eq_refl | ].
    simpl in Hcode. apply andb_true_iff in Hcode.
    destruct Hcode as [Hhandlers_closed Hbody_closed].
    apply kresult_under_step; [ | exact Hbody_closed | exact Hstatics ].
    intros k' Hk'. rewrite !resolve_rec_closures.
    destruct (lookup k' handlers) as [h | ] eqn:Hlookup.
    + pose proof (lookup_in _ _ _ Hlookup) as Hin.
      apply KUnder_closure; [ | exact Hhandlers_closed | ].
      * rewrite forallb_forall in Hhandlers_closed.
        exact (Hhandlers_closed (k', h) Hin).
      * intros k'' Hk'' Hfree. apply Hconts.
        rewrite among_let_cont_recursive, Hfree.
        rewrite among_app in Hk''. apply orb_true_iff in Hk''.
        destruct Hk'' as [Hk'' | Hk''].
        -- rewrite (among_group handlers k' h k'' Hin Hk''). reflexivity.
        -- rewrite Hk''. reflexivity.
    + assert (Hfree : among k' (map fst handlers) = false)
        by exact (lookup_none_among k' handlers Hlookup).
      apply Hconts. rewrite among_let_cont_recursive, Hk', Hfree.
      rewrite orb_true_r. reflexivity.
  - (* Apply *)
    rewrite !step_apply.
    destruct (eval_simple vars (ap_callee ap)) as [callee | ];
      [ | exact eq_refl ].
    destruct (eval_simples vars (ap_args ap)) as [vs | ]; [ | exact eq_refl ].
    destruct (eval_simples vars (exn_extra_simples ap)) as [extra | ];
      [ | exact eq_refl ].
    assert (Hreturn :
      kunder (resolve (ap_continuation ap) conts)
        (resolve (ap_continuation ap) conts')).
    { apply Hconts. apply among_In. left. reflexivity. }
    assert (Hexn :
      kunder (resolve (ap_exn_continuation ap) conts)
        (resolve (ap_exn_continuation ap) conts')).
    { apply Hconts. apply among_In. right. left. reflexivity. }
    unfold call_function.
    apply (run_call_kunder _ _ (ap_call_kind ap));
      [ exact Hstatics | apply shape_of_call_calls | exact Hreturn
      | apply with_extra_args_kunder; exact Hexn | ].
    intros partial.
    exact
      (apply_cont_value_kunder _ _ Hreturn [partial] statics hp rd Hstatics).
  - (* Apply_cont *)
    rewrite !step_apply_cont.
    destruct (eval_simples vars (ac_args ac)) as [vs | ]; [ | exact eq_refl ].
    unfold apply_continuation.
    apply apply_cont_value_kunder; [ | exact Hstatics ].
    apply Hconts. apply among_In. left. reflexivity.
  - (* Switch *)
    rewrite !step_switch.
    destruct (eval_simple vars scrutinee) as [v | ]; [ | exact eq_refl ].
    destruct (naked_immediate_of_value v) as [i | ]; [ | exact eq_refl ].
    destruct (find_arm i arms) as [ac | ] eqn:Harm; [ | exact eq_refl ].
    apply kresult_under_step; [ | reflexivity | exact Hstatics ].
    intros k Hk. apply Hconts. apply among_In.
    change (free_continuations_of_expr (Switch scrutinee arms))
      with (flat_map (fun arm => apply_cont_continuations (snd arm)) arms).
    apply in_flat_map. exists (i, ac).
    split; [ exact (find_arm_in i arms ac Harm) | ].
    apply among_In. exact Hk.
  - (* Invalid *)
    rewrite !step_invalid. exact eq_refl.
Qed.

(* A run of the two states. *)
Lemma run_kunder_steps (n : nat) :
  ∀ s s' t : state,
    kstate_under s s' ->
    run n s = Step t ->
    ∃ t' : state, run n s' = Step t' ∧ kstate_under t t'.
Proof.
  induction n as [ | n IH]; intros s s' t Hunder; simpl.
  - intros [= <-]. exists s'. split; [ reflexivity | exact Hunder ].
  - generalize (step_kunder s s' Hunder).
    destruct (step s) as [s1 | k vs hp rd | ]; unfold kresult_under;
      [ | discriminate | discriminate ].
    intros (s1' & Hstep' & Hunder1) Hrun. rewrite Hstep'.
    exact (IH s1 s1' t Hunder1 Hrun).
Qed.

Lemma run_kunder_wrong (n : nat) :
  ∀ s s' : state,
    kstate_under s s' -> run n s = Undefined -> run n s' = Undefined.
Proof.
  induction n as [ | n IH]; intros s s' Hunder; simpl; [ discriminate | ].
  generalize (step_kunder s s' Hunder).
  destruct (step s) as [s1 | k vs hp rd | ]; unfold kresult_under.
  - intros (s1' & Hstep' & Hunder1) Hrun. rewrite Hstep'.
    exact (IH s1 s1' Hunder1 Hrun).
  - discriminate.
  - intros Hstep' _. rewrite Hstep'. reflexivity.
Qed.

(* The unit on its own and the unit from [base], before a step. *)
Lemma initial_kunder (e : expr) (vars : env) (statics : static_env)
    (hp : heap) (rd : read_record) :
  code_kclosed e = true ->
  static_code_kclosed statics ->
  kstate_under (State e vars [] statics hp rd)
    (State e vars base statics hp rd).
Proof.
  intros Hcode Hstatics.
  apply kstate_under_intro; [ | exact Hcode | exact Hstatics ].
  intros k _. exact (KUnder_outer k).
Qed.

End KUnder.

Lemma run_kunder (base : cont_env) (e : expr) (vars : env)
    (statics : static_env) (hp : heap) (rd : read_record) (n : nat)
    (s : state) :
  code_kclosed e = true ->
  static_code_kclosed statics ->
  run n (State e vars [] statics hp rd) = Step s ->
  ∃ s' : state,
    run n (State e vars base statics hp rd) = Step s'
    ∧ same_but_conts s s'.
Proof.
  intros Hcode Hstatics Hrun.
  destruct
    (run_kunder_steps base n _ _ s
       (initial_kunder base e vars statics hp rd Hcode Hstatics) Hrun)
    as (s' & Hrun' & Hunder).
  exists s'. split; [ exact Hrun' | exact (proj1 Hunder) ].
Qed.

Lemma exit_kunder (base : cont_env) (e : expr) (vars : env)
    (statics : static_env) (hp : heap) (rd : read_record) (n : nat)
    (last : state) (k : continuation) (vs : list value) (hp' : heap)
    (rd' : read_record) :
  code_kclosed e = true ->
  static_code_kclosed statics ->
  run n (State e vars [] statics hp rd) = Step last ->
  step last = Exit k vs hp' rd' ->
  ∃ last' : state,
    run n (State e vars base statics hp rd) = Step last'
    ∧ same_but_conts last last'
    ∧ step last'
      = apply_cont_value (resolve k base) vs (state_statics last) hp' rd'.
Proof.
  intros Hcode Hstatics Hrun Hstep.
  destruct
    (run_kunder_steps base n _ _ last
       (initial_kunder base e vars statics hp rd Hcode Hstatics) Hrun)
    as (last' & Hrun' & Hunder).
  exists last'. split; [ exact Hrun' | ].
  split; [ exact (proj1 Hunder) | ].
  pose proof (step_kunder base last last' Hunder) as H.
  rewrite Hstep in H. exact H.
Qed.

Lemma wrong_kunder (base : cont_env) (e : expr) (vars : env)
    (statics : static_env) (hp : heap) (rd : read_record) (n : nat) :
  code_kclosed e = true ->
  static_code_kclosed statics ->
  run n (State e vars [] statics hp rd) = Undefined ->
  run n (State e vars base statics hp rd) = Undefined.
Proof.
  intros Hcode Hstatics.
  exact (run_kunder_wrong base n _ _
           (initial_kunder base e vars statics hp rd Hcode Hstatics)).
Qed.

(* ======================================================================== *)
(* The runs from [ret_base]                                                 *)
(* ======================================================================== *)

Section KRet.

Variable r : continuation.
Variable x : variable.

Local Abbreviation ret_ac := (W16U.ret_ac r x).
Local Abbreviation ret_base := (W16U.ret_base r x).
Local Abbreviation ret_ok := W16U.ret_ok.
Local Abbreviation alone := W16U.alone.
Local Abbreviation under := (W16U.under r x).
Local Abbreviation ret_apply_cases := (W16U.ret_apply_cases r x).
Local Abbreviation ret_apply_ok := (W16U.ret_apply_ok r x).
Local Abbreviation resolve_ret_base := (W16U.resolve_ret_base r x).
Local Abbreviation run_exit_last := W16U.run_exit_last.
Local Abbreviation run_step_succ := W16U.run_step_succ.
Local Abbreviation run_ended_agree := W16U.run_ended_agree.

Lemma empty_static_code_kclosed : static_code_kclosed empty_static_env.
Proof. unfold static_code_kclosed. constructor. Qed.

(* What the run from [ret_base] comes to one step after the last state of
   an exit of the run on its own. *)
Lemma under_after_exit_k (e : expr) (m : nat) (last : state)
    (k : continuation) (vs : list value) (hp : heap) (rd : read_record) :
  code_kclosed e = true ->
  run m (alone e) = Step last -> step last = Exit k vs hp rd ->
  run (S m) (under e)
  = apply_cont_value (resolve k ret_base) vs (state_statics last) hp rd.
Proof.
  intros Hcode Hm Hl. unfold W16U.under.
  destruct (exit_kunder ret_base e [] empty_static_env empty_heap no_reads m
              last k vs hp rd Hcode empty_static_code_kclosed Hm Hl)
    as (last' & Hm' & _ & Hs').
  rewrite (run_step_succ m _ _ Hm'). exact Hs'.
Qed.

(* An exit of the run on its own, by another continuation than [r] or with
   values that the handler takes, is one of the run from [ret_base]. *)
Lemma alone_exit_under_k (e : expr) (n : nat) (k : continuation)
    (vs : list value) (hp : heap) (rd : read_record) :
  code_kclosed e = true ->
  run n (alone e) = Exit k vs hp rd ->
  (k <> r ∨ ret_ok vs) ->
  ∃ (m : nat) (rd' : read_record), run m (under e) = Exit k vs hp rd'.
Proof.
  intros Hcode Hn Hk.
  destruct (run_exit_last n _ _ _ _ _ Hn) as (m & last & Hm & Hl).
  pose proof (under_after_exit_k e m last k vs hp rd Hcode Hm Hl) as Hu.
  rewrite resolve_ret_base in Hu.
  destruct (Pos.eqb k r) eqn:Hkr.
  - apply Pos.eqb_eq in Hkr. subst k.
    destruct Hk as [Hk | Hok]; [ exfalso; exact (Hk eq_refl) | ].
    destruct (ret_apply_ok vs (state_statics last) hp rd Hok)
      as (s1 & Hs1 & Hstep & _).
    rewrite Hs1 in Hu.
    exists (S (S m)), rd. rewrite (run_step_succ (S m) _ _ Hu). exact Hstep.
  - exists (S m), rd. exact Hu.
Qed.

(* An exit of the run from [ret_base] is one of the run on its own. *)
Lemma under_exit_alone_k (e : expr) (n : nat) (k : continuation)
    (vs : list value) (hp : heap) (rd : read_record) :
  code_kclosed e = true ->
  run n (under e) = Exit k vs hp rd ->
  ∃ (m : nat) (rd' : read_record), run m (alone e) = Exit k vs hp rd'.
Proof.
  intros Hcode Hn.
  destruct (run n (alone e)) as [s | k' vs' hp' rd' | ] eqn:Ha.
  - destruct (run_kunder ret_base e [] empty_static_env empty_heap no_reads n
                s Hcode empty_static_code_kclosed Ha)
      as (s' & Hs' & _).
    unfold W16U.under in Hn. rewrite Hs' in Hn. discriminate Hn.
  - destruct (run_exit_last n _ _ _ _ _ Ha) as (m & last & Hm & Hl).
    pose proof (under_after_exit_k e m last k' vs' hp' rd' Hcode Hm Hl) as Hu.
    rewrite resolve_ret_base in Hu.
    assert (Hend : ∀ s', run n (under e) <> Step s')
      by (intros s' H; rewrite Hn in H; discriminate H).
    destruct (Pos.eqb k' r) eqn:Hkr.
    + destruct (ret_apply_cases vs' (state_statics last) hp' rd')
        as [Hund | (s1 & _ & Hs1 & Hstep & _)].
      * rewrite Hund in Hu.
        assert (Hend' : ∀ s', run (S m) (under e) <> Step s')
          by (intros s' H; rewrite Hu in H; discriminate H).
        pose proof (run_ended_agree n (S m) _ Hend Hend') as Heq.
        rewrite Hn, Hu in Heq. discriminate Heq.
      * rewrite Hs1 in Hu.
        pose proof (run_step_succ (S m) _ _ Hu) as Hu2. rewrite Hstep in Hu2.
        assert (Hend' : ∀ s', run (S (S m)) (under e) <> Step s')
          by (intros s' H; rewrite Hu2 in H; discriminate H).
        pose proof (run_ended_agree n (S (S m)) _ Hend Hend') as Heq.
        rewrite Hn, Hu2 in Heq. injection Heq as -> -> -> ->.
        apply Pos.eqb_eq in Hkr. subst k'. exists n, rd'. exact Ha.
    + assert (Hend' : ∀ s', run (S m) (under e) <> Step s')
        by (intros s' H; rewrite Hu in H; discriminate H).
      pose proof (run_ended_agree n (S m) _ Hend Hend') as Heq.
      rewrite Hn, Hu in Heq. injection Heq as -> -> -> ->.
      exists n, rd'. exact Ha.
  - pose proof (wrong_kunder ret_base e [] empty_static_env empty_heap no_reads
                  n Hcode empty_static_code_kclosed Ha) as Hw.
    unfold W16U.under in Hn. rewrite Hw in Hn. discriminate Hn.
Qed.

(* The run from [ret_base] goes wrong only where the run on its own does,
   or exits by [r] with values that the handler does not take. *)
Lemma under_wrong_alone_k (e : expr) (n : nat) :
  code_kclosed e = true ->
  run n (under e) = Undefined ->
  (∃ m : nat, run m (alone e) = Undefined)
  ∨ ∃ (m : nat) (vs : list value) (hp : heap) (rd : read_record),
      run m (alone e) = Exit r vs hp rd ∧ ~ ret_ok vs.
Proof.
  intros Hcode Hn.
  destruct (run n (alone e)) as [s | k' vs' hp' rd' | ] eqn:Ha.
  - destruct (run_kunder ret_base e [] empty_static_env empty_heap no_reads n
                s Hcode empty_static_code_kclosed Ha)
      as (s' & Hs' & _).
    unfold W16U.under in Hn. rewrite Hs' in Hn. discriminate Hn.
  - destruct (run_exit_last n _ _ _ _ _ Ha) as (m & last & Hm & Hl).
    pose proof (under_after_exit_k e m last k' vs' hp' rd' Hcode Hm Hl) as Hu.
    rewrite resolve_ret_base in Hu.
    assert (Hend : ∀ s', run n (under e) <> Step s')
      by (intros s' H; rewrite Hn in H; discriminate H).
    destruct (Pos.eqb k' r) eqn:Hkr.
    + apply Pos.eqb_eq in Hkr. subst k'. right.
      exists n, vs', hp', rd'. split; [ exact Ha | ].
      intros Hok.
      destruct (ret_apply_ok vs' (state_statics last) hp' rd' Hok)
        as (s1 & Hs1 & Hstep & _).
      rewrite Hs1 in Hu.
      pose proof (run_step_succ (S m) _ _ Hu) as Hu2. rewrite Hstep in Hu2.
      assert (Hend' : ∀ s', run (S (S m)) (under e) <> Step s')
        by (intros s' H; rewrite Hu2 in H; discriminate H).
      pose proof (run_ended_agree n (S (S m)) _ Hend Hend') as Heq.
      rewrite Hn, Hu2 in Heq. discriminate Heq.
    + exfalso.
      assert (Hend' : ∀ s', run (S m) (under e) <> Step s')
        by (intros s' H; rewrite Hu in H; discriminate H).
      pose proof (run_ended_agree n (S m) _ Hend Hend') as Heq.
      rewrite Hn, Hu in Heq. discriminate Heq.
  - left. exists n. exact Ha.
Qed.

(* Refinement of the two runs from [ret_base] is refinement of the two
   runs on their own, where the first exits by [r] only with one value of
   kind [Value]. *)
Theorem refines_of_under_k (p q : expr) :
  code_kclosed p = true -> code_kclosed q = true ->
  (∀ (n : nat) (vs : list value) (hp : heap) (rd : read_record),
     run n (alone p) = Exit r vs hp rd -> ret_ok vs) ->
  refines (under p) (under q) -> refines (alone p) (alone q).
Proof.
  intros Hp Hq Hok [Hex Hend].
  assert (Hwrong : behaves (under p) Goes_wrong ->
                   behaves (alone p) Goes_wrong).
  { intros [n Hn].
    destruct (under_wrong_alone_k p n Hp Hn)
      as [(m & Hm) | (m & vs & hp & rd & Hm & Hnok)];
      [ exists m; exact Hm | ].
    exfalso. exact (Hnok (Hok m vs hp rd Hm)). }
  assert (Hback : ∀ k vs hp,
            behaves (under p) (Exits k vs hp) ->
            behaves (alone p) (Exits k vs hp)).
  { intros k vs hp (n & rd & Hn).
    destruct (under_exit_alone_k p n k vs hp rd Hp Hn) as (m & rd' & Hm).
    exists m, rd'. exact Hm. }
  split.
  - intros k vs hp (n & rd & Hn).
    assert (Hk : k <> r ∨ ret_ok vs).
    { destruct (Pos.eqb k r) eqn:Hkr.
      - apply Pos.eqb_eq in Hkr. subst k. right. exact (Hok n vs hp rd Hn).
      - left. intros ->. rewrite Pos.eqb_refl in Hkr. discriminate Hkr. }
    destruct (alone_exit_under_k p n k vs hp rd Hp Hn Hk) as (m & rd' & Hm).
    destruct (Hex k vs hp (ex_intro _ m (ex_intro _ rd' Hm)))
      as (m' & rd'' & Hm').
    destruct (under_exit_alone_k q m' k vs hp rd'' Hq Hm') as (j & rdj & Hj).
    exists j, rdj. exact Hj.
  - intros b Hb Hbeh. destruct b as [k vs hp | | ];
      [ | | exfalso; exact (Hb eq_refl) ].
    + destruct Hbeh as (n & rd & Hn).
      destruct (run_exit_last n _ _ _ _ _ Hn) as (m & last & Hm & Hl).
      pose proof (under_after_exit_k q m last k vs hp rd Hq Hm Hl) as Hu.
      rewrite resolve_ret_base in Hu.
      assert (Hgo : behaves (under q) (Exits k vs hp) ∨
                    behaves (under q) Goes_wrong).
      { destruct (Pos.eqb k r) eqn:Hkr.
        - destruct (ret_apply_cases vs (state_statics last) hp rd)
            as [Hund | (s1 & _ & Hs1 & Hstep & _)].
          + right. exists (S m). rewrite Hu. exact Hund.
          + left. rewrite Hs1 in Hu. exists (S (S m)), rd.
            rewrite (run_step_succ (S m) _ _ Hu). apply Pos.eqb_eq in Hkr.
            subst k. exact Hstep.
        - left. exists (S m), rd. exact Hu. }
      destruct Hgo as [Hgo | Hgo].
      * destruct (Hend (Exits k vs hp) ltac:(discriminate) Hgo) as [Hs | Hs];
          [ left; exact (Hback _ _ _ Hs) | right; exact (Hwrong Hs) ].
      * right.
        destruct (Hend Goes_wrong ltac:(discriminate) Hgo) as [Hs | Hs];
          exact (Hwrong Hs).
    + destruct Hbeh as (n & Hn).
      pose proof (wrong_kunder ret_base q [] empty_static_env empty_heap
                    no_reads n Hq empty_static_code_kclosed Hn) as Hw.
      right. destruct (Hend Goes_wrong ltac:(discriminate)
                         (ex_intro _ n Hw)) as [Hs | Hs];
        exact (Hwrong Hs).
Qed.



(* What a continuation stands for in the run on its own and in the run
   from [ret_base]: [cont_over_ok] and [cont_rem_ok] of the one are those
   of the other. *)
Lemma under_cont_over_ok_k (OV : code_id -> Prop) (S : static_env)
    (c c' : cont_value) :
  kunder ret_base c c' ->
  ∀ vs : list value, cont_over_ok OV S c vs -> cont_over_ok OV S c' vs.
Proof.
  induction 1 as [k | h vars conts conts' rec _ _ _ | c c' extra _ IH
                 | rem ra rta ret ret' exn exn' _ IHr _ _];
    intros vs Hok.
  - rewrite resolve_ret_base. destruct (Pos.eqb k r); exact I.
  - exact I.
  - exact (IH _ Hok).
  - cbn [cont_over_ok] in Hok |- *.
    destruct vs as [ | v [ | v0 vs]]; try exact I.
    exact (shape_over_ok_mono _ _ S _ _ _ (fun _ H => H) IHr Hok).
Qed.

Lemma under_cont_rem_ok_k (REM : code_id -> Prop) (S : static_env)
    (c c' : cont_value) :
  kunder ret_base c c' ->
  ∀ vs : list value, cont_rem_ok REM S c vs -> cont_rem_ok REM S c' vs.
Proof.
  induction 1 as [k | h vars conts conts' rec _ _ _ | c c' extra _ IH
                 | rem ra rta ret ret' exn exn' _ IHr _ _];
    intros vs Hok.
  - rewrite resolve_ret_base. destruct (Pos.eqb k r); exact I.
  - exact I.
  - exact (IH _ Hok).
  - cbn [cont_rem_ok] in Hok |- *.
    destruct vs as [ | v [ | v0 vs]]; try exact I.
    destruct Hok as [Hc Hok]. split; [ exact Hc | ].
    exact (shape_over_ok_mono _ _ S _ _ _ (fun _ H => H) IHr Hok).
Qed.

Lemma among_head (k : continuation) (l : list continuation) :
  among k (k :: l) = true.
Proof. cbn. rewrite Pos.eqb_refl. reflexivity. Qed.

Lemma kstate_under_over_ok (OV : code_id -> Prop) (s s' : state) :
  kstate_under ret_base s s' -> step_over_ok OV s -> step_over_ok OV s'.
Proof.
  intros ((He & Hv & Hst & _) & Hc & _). unfold step_over_ok.
  rewrite <- He, <- Hv, <- Hst.
  destruct (state_expr s) eqn:Hs; try exact (fun H => H).
  - intros H callee vs Hcal Hvs.
    refine (shape_over_ok_mono _ _ _ _ _ _ (fun _ H => H) _
              (H callee vs Hcal Hvs)).
    apply under_cont_over_ok_k. apply Hc. try rewrite Hs. apply among_head.
  - intros H vs Hvs.
    refine (under_cont_over_ok_k _ _ _ _ _ vs (H vs Hvs)).
    apply Hc. try rewrite Hs. cbn [free_continuations_of_expr].
    unfold apply_cont_continuations. apply among_head.
Qed.

Lemma kstate_under_rem_ok (REM : code_id -> Prop) (s s' : state) :
  kstate_under ret_base s s' -> step_rem_ok REM s -> step_rem_ok REM s'.
Proof.
  intros ((He & Hv & Hst & _) & Hc & _). unfold step_rem_ok.
  rewrite <- He, <- Hv, <- Hst.
  destruct (state_expr s) eqn:Hs; try exact (fun H => H).
  - intros H callee vs Hcal Hvs.
    refine (shape_over_ok_mono _ _ _ _ _ _ (fun _ H => H) _
              (H callee vs Hcal Hvs)).
    apply under_cont_rem_ok_k. apply Hc. try rewrite Hs. apply among_head.
  - intros H vs Hvs.
    refine (under_cont_rem_ok_k _ _ _ _ _ vs (H vs Hvs)).
    apply Hc. try rewrite Hs. cbn [free_continuations_of_expr].
    unfold apply_cont_continuations. apply among_head.
Qed.

Lemma kstate_under_flow_ok (RCH : bool -> variable -> code_id -> Prop)
    (s s' : state) :
  kstate_under ret_base s s' ->
  FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok RCH s ->
  FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok RCH s'.
Proof.
  intros ((He & Hv & Hst & _) & _ & _).
  unfold FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok.
  rewrite <- He, <- Hv, <- Hst. exact (fun H => H).
Qed.

(* A predicate of every state of the run on its own that the states the
   run from [ret_base] relates to them keep, and that the state of the
   handler has, holds of every state of the run from [ret_base]. *)
Lemma run_pred_under_k (P : state -> Prop) (e : expr) :
  code_kclosed e = true ->
  (∀ s s' : state, kstate_under ret_base s s' -> P s -> P s') ->
  (∀ s1 : state,
     state_expr s1 = Apply_cont ret_ac -> state_conts s1 = [] -> P s1) ->
  (∀ (n : nat) (s : state), run n (alone e) = Step s -> P s) ->
  ∀ (n : nat) (s' : state), run n (under e) = Step s' -> P s'.
Proof.
  intros Hcode Hkeep Hret Halone.
  assert (Hgen : ∀ (n : nat) (s s0 : state),
            kstate_under ret_base s s0 ->
            (∀ (m : nat) (t : state), run m s = Step t -> P t) ->
            ∀ s' : state, run n s0 = Step s' -> P s').
  { induction n as [ | n IH]; intros s s0 Hu Hs s' Hrun.
    - cbn in Hrun. injection Hrun as <-.
      exact (Hkeep s s0 Hu (Hs 0 s eq_refl)).
    - rewrite run_succ in Hrun.
      pose proof (step_kunder ret_base s s0 Hu) as Hstep.
      destruct (step s) as [s1 | k vs hp rd | ] eqn:Hs1; cbn in Hstep.
      + destruct Hstep as (s1' & Hs1' & Hu1). rewrite Hs1' in Hrun.
        refine (IH s1 s1' Hu1 _ s' Hrun).
        intros m t Ht. apply (Hs (S m)). rewrite run_succ, Hs1. exact Ht.
      + rewrite Hstep, resolve_ret_base in Hrun.
        destruct (Pos.eqb k r); [ | destruct n; discriminate Hrun ].
        destruct (ret_apply_cases vs (state_statics s) hp rd)
          as [Hund | (s1 & _ & Ha & Hst & Hex & Hco)].
        * rewrite Hund in Hrun. destruct n; discriminate Hrun.
        * rewrite Ha in Hrun. destruct n as [ | n].
          -- cbn in Hrun. injection Hrun as <-. exact (Hret s1 Hex Hco).
          -- rewrite run_succ, Hst in Hrun. discriminate Hrun.
      + rewrite Hstep in Hrun. destruct n; discriminate Hrun. }
  intros n s' Hrun.
  exact (Hgen n (alone e) (under e)
           (initial_kunder ret_base e [] empty_static_env empty_heap no_reads
              Hcode empty_static_code_kclosed)
           Halone s' Hrun).
Qed.


(* A value observed equal to one of kind [Value] is of kind [Value]. *)
Lemma observed_equal_kind (v v' : value) :
  observed_equal v v' -> kind_of_value v = kind_of_value v'.
Proof.
  destruct v, v'; cbn [observed_equal kind_of_value]; try contradiction;
    try (intros _; reflexivity).
  intros ->. reflexivity.
Qed.

Lemma ret_ok_related (vs vs' : list value) :
  values_related observed_equal vs vs' -> ret_ok vs -> ret_ok vs'.
Proof.
  intros Hrel (v & -> & Hv).
  destruct vs' as [ | v' [ | v'' vs']]; cbn in Hrel;
    [ contradiction | | destruct Hrel as (_ & []) ].
  exists v'. split; [ reflexivity | ].
  rewrite <- (observed_equal_kind v v' (proj1 Hrel)). exact Hv.
Qed.

(* Refinement up to observation of [e] by [p], and of [p] by [q] from
   [ret_base], where [e] exits by [r] with one value of kind [Value]
   only, is refinement of [e] by [q] up to observation. *)
Theorem refines_observably_of_under (e p q : expr) :
  code_kclosed p = true -> code_kclosed q = true ->
  refines_observably (alone e) (alone p) ->
  (∀ (n : nat) (vs : list value) (hp : heap) (rd : read_record),
     run n (alone e) = Exit r vs hp rd -> ret_ok vs) ->
  refines (under p) (under q) -> refines_observably (alone e) (alone q).
Proof.
  intros Hp Hq (O1 & O2 & O3) Hok [Hex Hend].
  assert (Hwrong : behaves (under p) Goes_wrong ->
                   behaves (alone e) Goes_wrong).
  { intros [n Hn].
    destruct (under_wrong_alone_k p n Hp Hn)
      as [(m & Hm) | (m & vs & hp & rd & Hm & Hnok)];
      [ exact (O3 (ex_intro _ m Hm)) | ].
    destruct (O2 r vs hp (ex_intro _ m (ex_intro _ rd Hm)))
      as [(vs0 & (n0 & rd0 & Hn0) & Hrel) | Hw]; [ | exact Hw ].
    exfalso. exact (Hnok (ret_ok_related vs0 vs Hrel (Hok n0 vs0 hp rd0 Hn0))).
  }
  assert (Hback : ∀ k vs hp,
            behaves (under p) (Exits k vs hp) ->
            behaves (alone p) (Exits k vs hp)).
  { intros k vs hp (n & rd & Hn).
    destruct (under_exit_alone_k p n k vs hp rd Hp Hn) as (m & rd' & Hm).
    exists m, rd'. exact Hm. }
  split; [ | split ].
  - intros k vs hp He.
    destruct (O1 k vs hp He) as (vs' & (n & rd & Hn) & Hrel).
    exists vs'. split; [ | exact Hrel ].
    assert (Hk : k <> r ∨ ret_ok vs').
    { destruct (Pos.eqb k r) eqn:Hkr.
      - apply Pos.eqb_eq in Hkr. subst k. right.
        destruct He as (n0 & rd0 & Hn0).
        exact (ret_ok_related vs vs' Hrel (Hok n0 vs hp rd0 Hn0)).
      - left. intros ->. rewrite Pos.eqb_refl in Hkr. discriminate Hkr. }
    destruct (alone_exit_under_k p n k vs' hp rd Hp Hn Hk) as (m & rd' & Hm).
    destruct (Hex k vs' hp (ex_intro _ m (ex_intro _ rd' Hm)))
      as (m' & rd'' & Hm').
    destruct (under_exit_alone_k q m' k vs' hp rd'' Hq Hm')
      as (j & rdj & Hj).
    exists j, rdj. exact Hj.
  - intros k vs' hp (n & rd & Hn).
    destruct (run_exit_last n _ _ _ _ _ Hn) as (m & last & Hm & Hl).
    pose proof (under_after_exit_k q m last k vs' hp rd Hq Hm Hl) as Hu.
    rewrite resolve_ret_base in Hu.
    assert (Hgo : behaves (under q) (Exits k vs' hp) ∨
                  behaves (under q) Goes_wrong).
    { destruct (Pos.eqb k r) eqn:Hkr.
      - destruct (ret_apply_cases vs' (state_statics last) hp rd)
          as [Hund | (s1 & _ & Hs1 & Hstep & _)].
        + right. exists (S m). rewrite Hu. exact Hund.
        + left. rewrite Hs1 in Hu. exists (S (S m)), rd.
          rewrite (run_step_succ (S m) _ _ Hu). apply Pos.eqb_eq in Hkr.
          subst k. exact Hstep.
      - left. exists (S m), rd. exact Hu. }
    destruct Hgo as [Hgo | Hgo].
    + destruct (Hend (Exits k vs' hp) ltac:(discriminate) Hgo) as [Hs | Hs];
        [ exact (O2 k vs' hp (Hback _ _ _ Hs)) | right; exact (Hwrong Hs) ].
    + right.
      destruct (Hend Goes_wrong ltac:(discriminate) Hgo) as [Hs | Hs];
        exact (Hwrong Hs).
  - intros [n Hn].
    pose proof (wrong_kunder ret_base q [] empty_static_env empty_heap
                  no_reads n Hq empty_static_code_kclosed Hn) as Hw.
    destruct (Hend Goes_wrong ltac:(discriminate) (ex_intro _ n Hw))
      as [Hs | Hs]; exact (Hwrong Hs).
Qed.

End KRet.

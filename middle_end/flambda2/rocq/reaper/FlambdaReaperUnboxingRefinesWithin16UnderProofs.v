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
   return continuation [r] of the unit to a handler that takes one value
   of kind [Value] and gives it to [r] ([ret_base]), and the runs of the
   units on their own (FlambdaReaperUnboxingRefinesWithin16Spec.v).

   - The run from [ret_base] is the run on its own and then, at an exit by
     [r], the handler (FlambdaRunUnderSpec.v): an exit by another
     continuation, or by [r] with one value of kind [Value], is one of the
     run from [ret_base] ([alone_exit_under]); every exit of the run from
     [ret_base] is one of the run on its own ([under_exit_alone]); the run
     from [ret_base] goes wrong only where the run on its own does or exits
     by [r] with other values ([under_wrong_alone]). So refinement of the
     two runs from [ret_base] is refinement of the two runs on their own,
     where the first exits by [r] with one value of kind [Value] only
     ([refines_of_under]).
   - What a continuation stands for in the one and the other
     (FlambdaRunUnderProofs.under) over-applies alike and calls alike by
     what is left of an over-application, and the flow at a call reads the
     variables and the static environment only: [flow_run], [over_run] and
     [rem_run] of the run on its own are those of the run from [ret_base]
     ([run_pred_under]).
   - The relation of FlambdaReaperUnboxingRefinesCallsSimProofs.v gives
     refinement of two related terms run from a continuation environment
     related to itself ([uc_refines_base]). *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel FlambdaMapSpec
  FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec FlambdaSemanticsProofs
  FlambdaBindersSpec FlambdaRunUnderSpec FlambdaRunUnderProofs
  FlambdaReaperGraphSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperRebuildProofs FlambdaReaperPartialGroupsProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs.
Import ListNotations.

Section Ret.

Variable r : continuation.
Variable x : variable.

Definition ret_ac : apply_cont :=
  {| ac_continuation := r; ac_args := [Var x]; ac_trap_action := None |}.

Definition ret_handler : continuation_handler :=
  Handler [x] (make_handler_metadata [Value]) (Apply_cont ret_ac).

Definition ret_closure : cont_value := Closure ret_handler [] [] [].

Definition ret_base : cont_env := [(r, ret_closure)].

Definition ret_ok (vs : list value) : Prop :=
  ∃ v : value, vs = [v] ∧ kind_of_value v = Value.

Definition alone (e : expr) : state :=
  State e [] [] empty_static_env empty_heap no_reads.

Definition under (e : expr) : state :=
  State e [] ret_base empty_static_env empty_heap no_reads.

Lemma ret_apply_cases (vs : list value) (S : static_env) (hp : heap)
    (rd : read_record) :
  apply_cont_value ret_closure vs S hp rd = Undefined
  ∨ ∃ s1 : state,
      ret_ok vs
      ∧ apply_cont_value ret_closure vs S hp rd = Step s1
      ∧ step s1 = Exit r vs hp rd
      ∧ state_expr s1 = Apply_cont ret_ac
      ∧ state_conts s1 = [].
Proof.
  unfold ret_closure, ret_handler. cbn [apply_cont_value hm_params_kinds
    hm_params_subkinds make_handler_metadata].
  destruct (kinds_eqb (map kind_of_value vs) [Value]) eqn:Hk;
    [ | left; reflexivity ].
  apply kinds_eqb_eq in Hk.
  destruct vs as [ | v [ | v' vs]]; try discriminate Hk.
  injection Hk as Hv. rewrite FlambdaSubkindProofs.values_of_subkinds_nil.
  cbn [bind_params rec_closures map app]. right.
  eexists. split; [ exists v; split; [ reflexivity | exact Hv ] | ].
  split; [ reflexivity | ]. split; [ | split; reflexivity ].
  rewrite step_apply_cont. unfold ret_ac. cbn.
  rewrite ?Pos.eqb_refl. reflexivity.
Qed.

Lemma ret_apply_ok (vs : list value) (S : static_env) (hp : heap)
    (rd : read_record) :
  ret_ok vs ->
  ∃ s1 : state,
    apply_cont_value ret_closure vs S hp rd = Step s1
    ∧ step s1 = Exit r vs hp rd
    ∧ state_expr s1 = Apply_cont ret_ac
    ∧ state_conts s1 = [].
Proof.
  intros (v & -> & Hv).
  destruct (ret_apply_cases [v] S hp rd) as [H | (s1 & _ & H)];
    [ | exists s1; exact H ].
  exfalso. revert H. unfold ret_closure, ret_handler.
  cbn [apply_cont_value hm_params_kinds hm_params_subkinds
       make_handler_metadata map]. rewrite Hv. cbn. discriminate.
Qed.

Lemma resolve_ret_base (k : continuation) :
  resolve k ret_base = if Pos.eqb k r then ret_closure else Outer k.
Proof.
  unfold resolve, ret_base. rewrite lookup_cons.
  destruct (Pos.eqb k r); reflexivity.
Qed.

Lemma run_exit_last (n : nat) :
  ∀ (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record),
    run n s = Exit k vs hp rd ->
    ∃ (m : nat) (last : state),
      run m s = Step last ∧ step last = Exit k vs hp rd.
Proof.
  induction n as [ | n IH]; intros s k vs hp rd Hrun; [ discriminate Hrun | ].
  rewrite run_succ in Hrun.
  destruct (step s) as [s1 | k' vs' hp' rd' | ] eqn:Hs.
  - destruct (IH s1 k vs hp rd Hrun) as (m & last & Hm & Hl).
    exists (S m), last. rewrite run_succ, Hs. split; [ exact Hm | exact Hl ].
  - exists 0, s. split; [ reflexivity | rewrite Hs; exact Hrun ].
  - discriminate Hrun.
Qed.

Lemma run_step_succ (m : nat) :
  ∀ (s last : state), run m s = Step last -> run (S m) s = step last.
Proof.
  induction m as [ | m IH]; intros s last Hrun.
  - cbn in Hrun. injection Hrun as <-. rewrite run_succ.
    destruct (step s); reflexivity.
  - rewrite run_succ in Hrun. rewrite run_succ.
    destruct (step s) as [s1 | | ]; [ | discriminate Hrun | discriminate Hrun ].
    exact (IH s1 last Hrun).
Qed.

Lemma run_ended_stable (n m : nat) (s : state) :
  (∀ s' : state, run n s <> Step s') -> run (n + m) s = run n s.
Proof.
  intros H. rewrite run_add. destruct (run n s) as [s' | | ]; [ | reflexivity
  | reflexivity ].
  exfalso. exact (H s' eq_refl).
Qed.

(* Two runs of one state that have ended agree. *)
Lemma run_ended_agree (n m : nat) (s : state) :
  (∀ s' : state, run n s <> Step s') ->
  (∀ s' : state, run m s <> Step s') ->
  run n s = run m s.
Proof.
  intros Hn Hm.
  rewrite <- (run_ended_stable n m s Hn), <- (run_ended_stable m n s Hm).
  rewrite Nat.add_comm. reflexivity.
Qed.

Lemma empty_static_code_closed : static_code_closed empty_static_env.
Proof. unfold static_code_closed. constructor. Qed.

(* What the run from [ret_base] comes to one step after the last state of
   an exit of the run on its own. *)
Lemma under_after_exit (e : expr) (m : nat) (last : state)
    (k : continuation) (vs : list value) (hp : heap) (rd : read_record) :
  code_closed e = true ->
  run m (alone e) = Step last -> step last = Exit k vs hp rd ->
  run (S m) (under e)
  = apply_cont_value (resolve k ret_base) vs (state_statics last) hp rd.
Proof.
  intros Hcode Hm Hl. unfold under.
  destruct (exit_under ret_base e [] empty_static_env empty_heap no_reads m
              last k vs hp rd Hcode empty_static_code_closed Hm Hl)
    as (last' & Hm' & _ & Hs').
  rewrite (run_step_succ m _ _ Hm'). exact Hs'.
Qed.

(* An exit of the run on its own, by another continuation than [r] or with
   values that the handler takes, is one of the run from [ret_base]. *)
Lemma alone_exit_under (e : expr) (n : nat) (k : continuation)
    (vs : list value) (hp : heap) (rd : read_record) :
  code_closed e = true ->
  run n (alone e) = Exit k vs hp rd ->
  (k <> r ∨ ret_ok vs) ->
  ∃ (m : nat) (rd' : read_record), run m (under e) = Exit k vs hp rd'.
Proof.
  intros Hcode Hn Hk.
  destruct (run_exit_last n _ _ _ _ _ Hn) as (m & last & Hm & Hl).
  pose proof (under_after_exit e m last k vs hp rd Hcode Hm Hl) as Hu.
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
Lemma under_exit_alone (e : expr) (n : nat) (k : continuation)
    (vs : list value) (hp : heap) (rd : read_record) :
  code_closed e = true ->
  run n (under e) = Exit k vs hp rd ->
  ∃ (m : nat) (rd' : read_record), run m (alone e) = Exit k vs hp rd'.
Proof.
  intros Hcode Hn.
  destruct (run n (alone e)) as [s | k' vs' hp' rd' | ] eqn:Ha.
  - destruct (run_under ret_base e [] empty_static_env empty_heap no_reads n
                s Hcode empty_static_code_closed Ha)
      as (s' & Hs' & _).
    unfold under in Hn. rewrite Hs' in Hn. discriminate Hn.
  - destruct (run_exit_last n _ _ _ _ _ Ha) as (m & last & Hm & Hl).
    pose proof (under_after_exit e m last k' vs' hp' rd' Hcode Hm Hl) as Hu.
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
  - pose proof (wrong_under ret_base e [] empty_static_env empty_heap no_reads
                  n Hcode empty_static_code_closed Ha) as Hw.
    unfold under in Hn. rewrite Hw in Hn. discriminate Hn.
Qed.

(* The run from [ret_base] goes wrong only where the run on its own does,
   or exits by [r] with values that the handler does not take. *)
Lemma under_wrong_alone (e : expr) (n : nat) :
  code_closed e = true ->
  run n (under e) = Undefined ->
  (∃ m : nat, run m (alone e) = Undefined)
  ∨ ∃ (m : nat) (vs : list value) (hp : heap) (rd : read_record),
      run m (alone e) = Exit r vs hp rd ∧ ~ ret_ok vs.
Proof.
  intros Hcode Hn.
  destruct (run n (alone e)) as [s | k' vs' hp' rd' | ] eqn:Ha.
  - destruct (run_under ret_base e [] empty_static_env empty_heap no_reads n
                s Hcode empty_static_code_closed Ha)
      as (s' & Hs' & _).
    unfold under in Hn. rewrite Hs' in Hn. discriminate Hn.
  - destruct (run_exit_last n _ _ _ _ _ Ha) as (m & last & Hm & Hl).
    pose proof (under_after_exit e m last k' vs' hp' rd' Hcode Hm Hl) as Hu.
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
Theorem refines_of_under (p q : expr) :
  code_closed p = true -> code_closed q = true ->
  (∀ (n : nat) (vs : list value) (hp : heap) (rd : read_record),
     run n (alone p) = Exit r vs hp rd -> ret_ok vs) ->
  refines (under p) (under q) -> refines (alone p) (alone q).
Proof.
  intros Hp Hq Hok [Hex Hend].
  assert (Hwrong : behaves (under p) Goes_wrong ->
                   behaves (alone p) Goes_wrong).
  { intros [n Hn].
    destruct (under_wrong_alone p n Hp Hn)
      as [(m & Hm) | (m & vs & hp & rd & Hm & Hnok)];
      [ exists m; exact Hm | ].
    exfalso. exact (Hnok (Hok m vs hp rd Hm)). }
  assert (Hback : ∀ k vs hp,
            behaves (under p) (Exits k vs hp) ->
            behaves (alone p) (Exits k vs hp)).
  { intros k vs hp (n & rd & Hn).
    destruct (under_exit_alone p n k vs hp rd Hp Hn) as (m & rd' & Hm).
    exists m, rd'. exact Hm. }
  split.
  - intros k vs hp (n & rd & Hn).
    assert (Hk : k <> r ∨ ret_ok vs).
    { destruct (Pos.eqb k r) eqn:Hkr.
      - apply Pos.eqb_eq in Hkr. subst k. right. exact (Hok n vs hp rd Hn).
      - left. intros ->. rewrite Pos.eqb_refl in Hkr. discriminate Hkr. }
    destruct (alone_exit_under p n k vs hp rd Hp Hn Hk) as (m & rd' & Hm).
    destruct (Hex k vs hp (ex_intro _ m (ex_intro _ rd' Hm)))
      as (m' & rd'' & Hm').
    destruct (under_exit_alone q m' k vs hp rd'' Hq Hm') as (j & rdj & Hj).
    exists j, rdj. exact Hj.
  - intros b Hb Hbeh. destruct b as [k vs hp | | ];
      [ | | exfalso; exact (Hb eq_refl) ].
    + destruct Hbeh as (n & rd & Hn).
      destruct (run_exit_last n _ _ _ _ _ Hn) as (m & last & Hm & Hl).
      pose proof (under_after_exit q m last k vs hp rd Hq Hm Hl) as Hu.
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
      pose proof (wrong_under ret_base q [] empty_static_env empty_heap
                    no_reads n Hq empty_static_code_closed Hn) as Hw.
      right. destruct (Hend Goes_wrong ltac:(discriminate)
                         (ex_intro _ n Hw)) as [Hs | Hs];
        exact (Hwrong Hs).
Qed.



(* What a continuation stands for in the run on its own and in the run
   from [ret_base]: [cont_over_ok] and [cont_rem_ok] of the one are those
   of the other. *)
Lemma under_cont_over_ok (OV : code_id -> Prop) (S : static_env)
    (c c' : cont_value) :
  FlambdaRunUnderProofs.under ret_base c c' ->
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

Lemma under_cont_rem_ok (REM : code_id -> Prop) (S : static_env)
    (c c' : cont_value) :
  FlambdaRunUnderProofs.under ret_base c c' ->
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

Lemma state_under_over_ok (OV : code_id -> Prop) (s s' : state) :
  state_under ret_base s s' -> step_over_ok OV s -> step_over_ok OV s'.
Proof.
  intros ((He & Hv & Hst & _) & Hc & _). unfold step_over_ok.
  rewrite <- He, <- Hv, <- Hst.
  destruct (state_expr s) eqn:Hs; try exact (fun H => H).
  - intros H callee vs Hcal Hvs.
    refine (shape_over_ok_mono _ _ _ _ _ _ (fun _ H => H) _
              (H callee vs Hcal Hvs)).
    apply under_cont_over_ok. apply Hc. try rewrite Hs. apply among_head.
  - intros H vs Hvs.
    refine (under_cont_over_ok _ _ _ _ _ vs (H vs Hvs)).
    apply Hc. try rewrite Hs. cbn [free_continuations_of_expr].
    unfold apply_cont_continuations. apply among_head.
Qed.

Lemma state_under_rem_ok (REM : code_id -> Prop) (s s' : state) :
  state_under ret_base s s' -> step_rem_ok REM s -> step_rem_ok REM s'.
Proof.
  intros ((He & Hv & Hst & _) & Hc & _). unfold step_rem_ok.
  rewrite <- He, <- Hv, <- Hst.
  destruct (state_expr s) eqn:Hs; try exact (fun H => H).
  - intros H callee vs Hcal Hvs.
    refine (shape_over_ok_mono _ _ _ _ _ _ (fun _ H => H) _
              (H callee vs Hcal Hvs)).
    apply under_cont_rem_ok. apply Hc. try rewrite Hs. apply among_head.
  - intros H vs Hvs.
    refine (under_cont_rem_ok _ _ _ _ _ vs (H vs Hvs)).
    apply Hc. try rewrite Hs. cbn [free_continuations_of_expr].
    unfold apply_cont_continuations. apply among_head.
Qed.

Lemma state_under_flow_ok (RCH : bool -> variable -> code_id -> Prop)
    (s s' : state) :
  state_under ret_base s s' ->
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
Lemma run_pred_under (P : state -> Prop) (e : expr) :
  code_closed e = true ->
  (∀ s s' : state, state_under ret_base s s' -> P s -> P s') ->
  (∀ s1 : state,
     state_expr s1 = Apply_cont ret_ac -> state_conts s1 = [] -> P s1) ->
  (∀ (n : nat) (s : state), run n (alone e) = Step s -> P s) ->
  ∀ (n : nat) (s' : state), run n (under e) = Step s' -> P s'.
Proof.
  intros Hcode Hkeep Hret Halone.
  assert (Hgen : ∀ (n : nat) (s s0 : state),
            state_under ret_base s s0 ->
            (∀ (m : nat) (t : state), run m s = Step t -> P t) ->
            ∀ s' : state, run n s0 = Step s' -> P s').
  { induction n as [ | n IH]; intros s s0 Hu Hs s' Hrun.
    - cbn in Hrun. injection Hrun as <-.
      exact (Hkeep s s0 Hu (Hs 0 s eq_refl)).
    - rewrite run_succ in Hrun.
      pose proof (step_under ret_base s s0 Hu) as Hstep.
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
           (initial_under ret_base e [] empty_static_env empty_heap no_reads
              Hcode empty_static_code_closed)
           Halone s' Hrun).
Qed.

End Ret.

Section Sim.

Variable M : list (node * unboxed_fields).
Hypothesis M_distinct : distinct (field_variables M) = true.
Variable dead : list variable.
Variable CS : code_id -> option code_shape.
Variable NR : code_id -> bool.
Variable RCH : bool -> variable -> code_id -> Prop.
Variable OV : code_id -> Prop.
Variable REM : code_id -> Prop.

(* [uc_refines_flow], from a continuation environment related to itself. *)
Lemma uc_refines_base (K : finite_map kshape) (base : cont_env)
    (p q : expr) :
  uc M dead CS NR RCH OV REM K p q ->
  conts_rel M dead CS NR RCH OV REM K base base ->
  conts_values_all (pa_ok empty_static_env) base ->
  flow_run RCH (State p [] base empty_static_env empty_heap no_reads) ->
  over_run OV (State p [] base empty_static_env empty_heap no_reads) ->
  rem_run REM (State p [] base empty_static_env empty_heap no_reads) ->
  refines (State p [] base empty_static_env empty_heap no_reads)
    (State q [] base empty_static_env empty_heap no_reads).
Proof.
  intros Huc Hconts Hpa Hfl Hov Hrm.
  apply (shrinking_refines
           (fun s0 t0 =>
              related2 M dead CS NR RCH OV REM s0 t0 ∧ pa_inv s0
              ∧ flow_run RCH s0 ∧ over_run OV s0 ∧ rem_run REM s0)
           eq measure).
  - intros s0 t0 (Hr & Hinv & Hfl0 & Hov0 & Hrm0).
    exact (answered_pa_inv M dead CS NR RCH OV REM s0 t0 Hinv Hfl0 Hov0 Hrm0
             (related2_answered M M_distinct dead CS NR RCH OV REM s0 t0 Hr
                Hinv (Hfl0 0 s0 eq_refl) (Hov0 0 s0 eq_refl)
                (Hrm0 0 s0 eq_refl))).
  - intros vs vs' ->. reflexivity.
  - split; [ | split; [ | split; [ exact Hfl | split; [ exact Hov
                                                     | exact Hrm ] ] ] ].
    + left. exists K. split; [ exact Huc | ].
      split; [ apply env_rel2_empty | split; [ exact Hconts | ] ].
      split; [ apply statics_rel_empty | repeat split ].
    + split; [ apply Forall_nil | split; [ exact Hpa | split ] ];
        [ apply Forall_nil | apply heap_values_all_empty ].
Qed.

End Sim.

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

(* The second rebuild with the return continuation of the unit described
   is the second rebuild (FlambdaReaperUnboxingRefinesWithin16Spec.v).

   The relation of the two rebuilds of
   FlambdaReaperUnboxingRefinesCallsProofs.v reads the decisions of the
   continuations described off the environment of the second rebuild
   ([ci_dec]). With the return continuation [r] of the unit described as
   a continuation of one parameter kept with a use, that environment gives
   [r] the decision [Keep Value], which the rebuild of the unit does not
   ([empty_unbox_env]). The two rebuilds are the same term
   ([rebuild_u_ext]): an [Apply_cont] of [r] keeps its arguments either
   way ([get_args_keep]); so does the exception continuation of a call
   ([rebuild_exn_extra_args_u_ext]); and the arguments of the wrapper of a
   call that returns to [r] are those of the decisions [[]], which keep
   each result at its kind, where the first result is of kind [Value]
   ([wrapper_args_keep]), which [returns_values_to] asks. Code is rebuilt
   from its own environment. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesWithin16Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs.
Import ListNotations.

Section Ext.

Variable fixed : bool.
Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable pdc : bool.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable ffu : positive.
Variable changed : list (node * closure_repr).
Variable r : continuation.

(* The decisions of the second, those of the first but at [r], which only
   the second describes, with one parameter kept. *)
Definition dec_ext (d d' : finite_map (list decision)) : Prop :=
  ∀ k : continuation,
    lookup k d' = lookup k d
    ∨ k = r ∧ lookup k d = None ∧ lookup k d' = Some [Decided (Keep Value)].

Definition env_ext (en en' : unbox_env) : Prop :=
  ue_env en' = ue_env en
  ∧ ue_drop_projections en' = ue_drop_projections en
  ∧ dec_ext (ue_decisions en) (ue_decisions en').

Lemma dec_ext_app (b d d' : finite_map (list decision)) :
  dec_ext d d' -> dec_ext (b ++ d) (b ++ d').
Proof.
  intros H k. rewrite !lookup_app.
  destruct (lookup k b); [ left; reflexivity | exact (H k) ].
Qed.

Lemma get_args_keep (en : rebuild_env) (kind : flambda_kind)
    (args : list simple) :
  get_args sol unboxed en [Decided (Keep kind)] args
  = get_args sol unboxed en [] args.
Proof.
  destruct args as [ | a args]; [ reflexivity | ]. cbn [get_args].
  destruct (get_args sol unboxed en [] args); reflexivity.
Qed.

Lemma get_args_nil (en : rebuild_env) (args : list simple) :
  get_args sol unboxed en [] args
  = Some (map (rewrite_simple (solution_without_unboxed sol unboxed) en) args).
Proof.
  induction args as [ | a args IH]; [ reflexivity | ].
  cbn [get_args map]. rewrite IH. reflexivity.
Qed.

Lemma rewrite_apply_cont_u_ext (en en' : unbox_env) (ac : apply_cont) :
  env_ext en en' ->
  rewrite_apply_cont_u sol unboxed en' ac
  = rewrite_apply_cont_u sol unboxed en ac.
Proof.
  intros (Henv & _ & Hd). unfold rewrite_apply_cont_u. rewrite Henv.
  destruct (Hd (ac_continuation ac)) as [-> | (_ & Hn & Hs)];
    [ reflexivity | ].
  rewrite Hn, Hs, get_args_keep, get_args_nil. reflexivity.
Qed.

Lemma rebuild_exn_extra_args_u_ext (en en' : unbox_env) (ap : apply_expr) :
  env_ext en en' ->
  rebuild_exn_extra_args_u sol unboxed en' ap
  = rebuild_exn_extra_args_u sol unboxed en ap.
Proof.
  intros (Henv & _ & Hd). unfold rebuild_exn_extra_args_u. rewrite Henv.
  destruct (Hd (ap_exn_continuation ap)) as [-> | (_ & Hn & Hs)];
    [ reflexivity | ].
  rewrite Hn, Hs. reflexivity.
Qed.

Lemma wrapper_args_keep
    (func : list (wrapper_decision * flambda_kind)) :
  (∀ (fd : wrapper_decision) (kind : flambda_kind)
     (rest : list (wrapper_decision * flambda_kind)),
     func = (fd, kind) :: rest -> kind = Value) ->
  wrapper_args_u fixed [Decided (Keep Value)] func
  = wrapper_args_u fixed [] func.
Proof.
  intros Hk. destruct func as [ | [fd kind] func]; [ reflexivity | ].
  rewrite (Hk fd kind func eq_refl). reflexivity.
Qed.

Lemma freshen_head (ds : list (decision * flambda_kind)) (n : positive)
    (fd : wrapper_decision) (kind : flambda_kind)
    (rest : list (wrapper_decision * flambda_kind)) :
  freshen_decisions ds n = (fd, kind) :: rest ->
  ∃ (d : decision) (ds' : list (decision * flambda_kind)),
    ds = (d, kind) :: ds'.
Proof.
  destruct ds as [ | [d k] ds]; cbn [freshen_decisions];
    [ discriminate | ].
  destruct d as [[k0 | ] | fields | k0]; cbn [freshen_decisions];
    try (intros [= _ <- _]; eexists _, _; reflexivity).
  destruct (rename_unboxed_field (Unboxed fields) n) as [[f0 | fs] n'];
    intros [= _ <- _]; eexists _, _; reflexivity.
Qed.

Lemma make_apply_wrapper_u_ext (ws : list param_subkind)
    (en en' : unbox_env) (ap : apply_expr)
    (fds : list (decision * flambda_kind)) (nr : bool) :
  env_ext en en' ->
  (ap_continuation ap = r ->
   ∀ (d : decision) (kind : flambda_kind)
     (rest : list (decision * flambda_kind)),
     fds = (d, kind) :: rest -> kind = Value) ->
  make_apply_wrapper_u fixed ffu None ws en' ap fds nr
  = make_apply_wrapper_u fixed ffu None ws en ap fds nr.
Proof.
  intros (_ & _ & Hd) Hk. unfold make_apply_wrapper_u.
  destruct (Hd (ap_continuation ap)) as [-> | (Hr & Hn & Hs)];
    [ reflexivity | ].
  rewrite Hn, Hs.
  rewrite wrapper_args_keep; [ reflexivity | ].
  intros fd kind rest Hf.
  destruct (freshen_head _ _ _ _ _ Hf) as (d & ds' & Hds).
  exact (Hk Hr d kind ds' Hds).
Qed.

Lemma combine_head {A B : Type} (l : list A) (l' : list B) (a : A) (b : B)
    (rest : list (A * B)) :
  combine l l' = (a, b) :: rest -> ∃ l'', l' = b :: l''.
Proof.
  destruct l as [ | x l], l' as [ | y l']; cbn [combine]; try discriminate.
  intros [= _ <- _]. eexists. reflexivity.
Qed.

Lemma rebuild_apply_u_ext (en en' : unbox_env) (ap : apply_expr) :
  env_ext en en' ->
  (ap_continuation ap = r ->
   forallb (kind_eqb Value) (unarize (ap_return_arity ap)) = true) ->
  rebuild_apply_u fixed F sol cannot_change code_deps pdc unit_code_ids
    codes unboxed ffu None en' ap
  = rebuild_apply_u fixed F sol cannot_change code_deps pdc unit_code_ids
      codes unboxed ffu None en ap.
Proof.
  intros Hext Hv. pose proof Hext as (Henv & _ & _).
  unfold rebuild_apply_u.
  rewrite Henv, (rebuild_exn_extra_args_u_ext _ _ _ Hext).
  unfold kept_arguments_u. rewrite Henv.
  destruct (_ || _); [ reflexivity | ].
  destruct (rebuild_exn_extra_args_u sol unboxed en ap); [ | reflexivity ].
  assert (Hhead : ∀ kinds : list flambda_kind,
            forallb (kind_eqb Value) kinds = true ->
            ∀ (k : flambda_kind) (rest : list flambda_kind),
              kinds = k :: rest -> k = Value).
  { intros kinds Hall k rest ->. cbn [forallb] in Hall.
    apply andb_true_iff in Hall as [Hk _].
    destruct k; try discriminate Hk; reflexivity. }
  destruct (apply_change_u _ _ _ _ _ _ _ ap) as [ | pds rds].
  - destruct (unboxed_of _ _); [ reflexivity | ].
    apply make_apply_wrapper_u_ext; [ exact Hext | ].
    intros Hr d kind rest Hf.
    destruct (unarize (ap_return_arity ap)) as [ | k0 ks] eqn:Hu;
      cbn [map] in Hf; [ discriminate Hf | ].
    injection Hf as _ <- _.
    exact (Hhead _ (Hv Hr) k0 ks eq_refl).
  - destruct (match apply_my_closure_u _ _ _ _ _ _ _ ap with
              | Some fields => _ | None => _ end); [ | reflexivity ].
    destruct (all_some _); [ | reflexivity ].
    apply make_apply_wrapper_u_ext; [ exact Hext | ].
    intros Hr d kind rest Hf.
    destruct (combine_head _ _ _ _ _ Hf) as (l'' & Hl).
    exact (Hhead _ (Hv Hr) kind l'' Hl).
Qed.

Lemma env_ext_ubind_set (en en' : unbox_env)
    (bound : list (variable * flambda_kind)) (projections : list variable)
    (drop : bool) :
  env_ext en en' ->
  env_ext (ubind_set en bound projections drop)
    (ubind_set en' bound projections drop).
Proof.
  intros (Henv & _ & Hd). unfold ubind_set. cbn [ue_env ue_decisions
  ue_drop_projections]. rewrite Henv.
  split; [ reflexivity | split; [ reflexivity | exact Hd ] ].
Qed.

Lemma env_ext_ubind_continuations (en en' : unbox_env)
    (bound : list (continuation * list decision)) :
  env_ext en en' ->
  env_ext (ubind_continuations en bound) (ubind_continuations en' bound).
Proof.
  intros (Henv & _ & Hd). unfold ubind_continuations.
  cbn [ue_env ue_decisions ue_drop_projections]. rewrite Henv.
  split; [ reflexivity | ].
  split; [ reflexivity | exact (dec_ext_app _ _ _ Hd) ].
Qed.

Abbreviation rx := (rebuild_expr_u fixed F sol cannot_change code_deps pdc
  unit_code_ids codes unboxed ffu changed None).
Abbreviation rh := (rebuild_handler_u fixed F sol cannot_change code_deps pdc
  unit_code_ids codes unboxed ffu changed None).

Lemma rebuild_binding_u_ext (en en' : unbox_env) (b : static_binding) :
  ue_env en' = ue_env en ->
  rebuild_binding_u fixed F sol cannot_change code_deps pdc unit_code_ids
    codes unboxed ffu changed None en' b
  = rebuild_binding_u fixed F sol cannot_change code_deps pdc unit_code_ids
      codes unboxed ffu changed None en b.
Proof.
  intros Henv. destruct b; cbn [rebuild_binding_u]; rewrite ?Henv;
    reflexivity.
Qed.

Lemma rebuild_u_ext :
  (∀ e : expr, ∀ en en' : unbox_env,
     env_ext en en' -> returns_values_to r e = true ->
     rx en' e = rx en e)
  ∧ (∀ h : continuation_handler, ∀ (en en' : unbox_env) (dc : bool)
       (ds : list decision),
       env_ext en en' -> handler_returns_values_to r h = true ->
       rh en' dc ds h = rh en dc ds h).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind;
    cbn [returns_values_to handler_returns_values_to].
  - intros x kind d body IH en en' Hext Hv.
    pose proof Hext as (Henv & Hdrop & _).
    assert (IHs : ∀ b p dr,
               rx (ubind_set en' b p dr) body = rx (ubind_set en b p dr) body)
      by (intros b p dr; exact (IH _ _ (env_ext_ubind_set _ _ b p dr Hext) Hv)).
    cbn [rebuild_expr_u]. unfold ubind_variables, ubind_variables_then.
    rewrite Henv, Hdrop, !IHs. reflexivity.
  - intros bindings body _ IH en en' Hext Hv.
    pose proof Hext as (Henv & _ & _).
    cbn [rebuild_expr_u]. unfold ubind_variables, ubind_variables_then.
    rewrite (IH _ _ (env_ext_ubind_set _ _ [] [] false Hext) Hv).
    f_equal. apply flat_map_ext. intros b.
    exact (rebuild_binding_u_ext _ _ b Henv).
  - intros k h body IHh IH en en' Hext Hv.
    apply andb_true_iff in Hv as [Hvh Hv].
    cbn [rebuild_expr_u]. cbv zeta.
    rewrite (IH _ _ (env_ext_ubind_continuations _ _ _ Hext) Hv).
    rewrite (IHh en en' true _ Hext Hvh). reflexivity.
  - intros handlers body IHh IH en en' Hext Hv.
    apply andb_true_iff in Hv as [Hvh Hv].
    cbn [rebuild_expr_u]. cbv zeta.
    match goal with
    | |- context [ubind_continuations en' ?b] =>
      pose proof (env_ext_ubind_continuations _ _ b Hext) as Hext'
    end.
    rewrite (IH _ _ Hext' Hv). f_equal.
    apply map_ext_in. intros [k h] Hin. f_equal.
    rewrite forallb_forall in Hvh. specialize (Hvh _ Hin).
    exact (IHh k h Hin _ _ false _ Hext' Hvh).
  - intros ap en en' Hext Hv. cbn [rebuild_expr_u].
    apply rebuild_apply_u_ext; [ exact Hext | ].
    intros Hr. rewrite Hr, Pos.eqb_refl in Hv. exact Hv.
  - intros ac en en' Hext _. cbn [rebuild_expr_u].
    unfold rebuild_apply_cont_u. rewrite (rewrite_apply_cont_u_ext _ _ ac Hext).
    reflexivity.
  - intros scrutinee arms en en' Hext _. cbn [rebuild_expr_u].
    pose proof Hext as (Henv & _ & _).
    unfold rebuild_switch_u. rewrite Henv. cbv zeta.
    erewrite flat_map_ext; [ reflexivity | ].
    intros [d ac]. rewrite (rewrite_apply_cont_u_ext _ _ ac Hext).
    reflexivity.
  - intros en en' _ _. reflexivity.
  - intros params metadata handler IH en en' dc ds Hext Hv.
    cbn [rebuild_handler_u]. unfold ubind_variables, ubind_variables_then.
    rewrite (IH _ _ (env_ext_ubind_set _ _ _ [] false Hext) Hv).
    reflexivity.
Qed.

End Ext.

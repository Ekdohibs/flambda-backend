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

(* The relation of the two runs of the traversal
   (FlambdaReaperUnboxingRefinesWithin10SimProofs.v) over the first
   rebuild with changes of calling convention
   (FlambdaReaperCallingConventions.rebuild_expr_cc), for code whose
   decisions keep the first parameters and delete the others and keep
   every result. Nothing here needs review.

   - Code that keeps its results. The first rebuild rebuilds the body of
     code that changes its calling convention from a continuation
     environment that gives its return continuation the mask of the
     results kept. A mask that keeps every parameter rebuilds as no mask
     does: an [Apply_cont] keeps its arguments ([filter_kept_true]), a
     call returns to its continuation with no wrapper, and the extra
     arguments of an exception continuation are kept ([rebuild_cc_ext]).
     So the body of code whose decisions keep every result is rebuilt as
     the body of code that keeps its calling convention
     ([rebuild_code_cc_results_kept]).
   - The induction ([step_traverse_cc]): that of
     FlambdaReaperUnboxingRefinesWithin10SimProofs.step_traverse over
     [rebuild_expr_cc]. A call of code that keeps its calling convention
     is rebuilt as the plain rebuild has it; a call of code that changes
     it, whose decisions keep every result and whose continuation keeps
     every parameter, returns to its continuation with no wrapper
     ([make_apply_wrapper_cc_none]), with its call kind not of unknown
     arity ([changing_known_arity]), and with the arguments that the
     decisions keep: where they are the first arguments of the call
     ([Hchanged]), it is a step of the relation
     (FlambdaReaperUnboxingRefinesWithin15SimProofs.step_apply_le, once
     its return arity, of which the traversal reads the number of results
     only, is that of the call: [traverse_apply_return_arity]).
   - The code ([step_traverse_code_cc], [step_traverse_bindings_cc]):
     code that keeps its calling convention, or whose decisions keep its
     first parameters and every result ([kept_results_code]), is rebuilt
     with its first parameters and the body of code that keeps its
     calling convention ([rebuild_code_cc_body]); with the code deps of
     the two runs related by
     FlambdaReaperUnboxingRefinesWithin16SimProofs.cds_le and of as many
     results ([cds_ret]), the aliases of its parameters are those of the
     unit ([step_code_params_firstn]) and its body is a step of the
     induction. *)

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
  FlambdaReaperUnboxingRefinesWithin16SimProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs.
Import ListNotations.

(* ======================================================================== *)
(* A mask that keeps every parameter                                        *)
(* ======================================================================== *)

(* The masks of [en'] are those of [en], but for continuations that [en]
   does not mask and [en'] masks keeping every parameter. *)
Definition kept_ext (en en' : rebuild_env) : Prop :=
  env_kinds en' = env_kinds en
  ∧ env_projections en' = env_projections en
  ∧ ∀ k : continuation,
      lookup k (rconts en') = lookup k (rconts en)
      ∨ (lookup k (rconts en) = None
         ∧ ∃ mask, lookup k (rconts en') = Some mask
                   ∧ forallb (fun keep => keep) mask = true).

Lemma kept_ext_bind_variables_then (en en' : rebuild_env)
    (bound : list (variable * flambda_kind)) (ps : list variable) :
  kept_ext en en' ->
  kept_ext (bind_variables_then en bound ps)
    (bind_variables_then en' bound ps).
Proof.
  intros (Hk & _ & Hc). split; [ cbn; rewrite Hk; reflexivity | ].
  split; [ reflexivity | exact Hc ].
Qed.

Lemma kept_ext_bind_variables (en en' : rebuild_env)
    (bound : list (variable * flambda_kind)) :
  kept_ext en en' ->
  kept_ext (bind_variables en bound) (bind_variables en' bound).
Proof. apply kept_ext_bind_variables_then. Qed.

Lemma kept_ext_bind_continuations (en en' : rebuild_env)
    (bound : list (continuation * list bool)) :
  kept_ext en en' ->
  kept_ext (bind_continuations en bound) (bind_continuations en' bound).
Proof.
  intros (Hk & _ & Hc). split; [ exact Hk | split; [ reflexivity | ] ].
  intros k. cbn [bind_continuations FlambdaReaperRebuild.env_conts].
  induction bound as [ | [k' m] bound IH]; [ exact (Hc k) | ].
  cbn [app]. rewrite !lookup_cons. destruct (Pos.eqb k k');
    [ left; reflexivity | exact IH ].
Qed.

Lemma firstn_all_true_repeat (l : list bool) (n : nat) :
  forallb (fun keep => keep) l = true -> (n <= length l)%nat ->
  firstn n l = repeat true n.
Proof.
  revert l. induction n as [ | n IH]; intros l H Hn; [ reflexivity | ].
  destruct l as [ | b l]; [ cbn in Hn; lia | ].
  cbn in H. apply andb_true_iff in H as [-> H]. cbn [firstn repeat].
  f_equal. apply IH; [ exact H | cbn in Hn; lia ].
Qed.

Lemma forallb_repeat_true (n : nat) :
  forallb (fun keep => keep) (repeat true n) = true.
Proof. induction n as [ | n IH]; [ reflexivity | exact IH ]. Qed.

Lemma firstn_all_true (mask : list bool) (n : nat) :
  forallb (fun keep => keep) mask = true ->
  firstn n (mask ++ repeat true n) = firstn n ([] ++ repeat true n).
Proof.
  intros Hm. cbn [app].
  rewrite !firstn_all_true_repeat;
    [ reflexivity | apply forallb_repeat_true | rewrite repeat_length; lia
    | rewrite forallb_app, Hm; apply forallb_repeat_true
    | rewrite length_app, repeat_length; lia ].
Qed.

Lemma tl_all_true (mask : list bool) :
  forallb (fun keep => keep) mask = true ->
  forallb (fun keep => keep) (tl mask) = true.
Proof.
  destruct mask as [ | b mask]; [ reflexivity | ].
  cbn. intros [_ H]%andb_true_iff. exact H.
Qed.

Lemma existsb_ext_eq {A : Type} (f g : A -> bool) (l : list A) :
  (∀ a, f a = g a) -> existsb f l = existsb g l.
Proof.
  intros H. induction l as [ | a l IH]; [ reflexivity | ].
  cbn. rewrite H, IH. reflexivity.
Qed.

Section Ext.

Variable F : facts.
Variable sol : solution.
Variable cc : node -> bool.
Variable cds : finite_map code_dep.
Variable pdc : bool.
Variable ucids : list code_id.
Variable codes : finite_map code_metadata.
Variable ff : positive.
Variable types : subkinds_rewriting.

Local Abbreviation rx := (rebuild_expr_cc F sol cc cds pdc ucids codes ff
  types).
Local Abbreviation rh := (rebuild_handler_cc F sol cc cds pdc ucids codes ff
  types).

Lemma kind_of_variable_ext (en en' : rebuild_env) (x : variable) :
  kept_ext en en' -> kind_of_variable en' x = kind_of_variable en x.
Proof.
  intros (Hk & _). unfold kind_of_variable. rewrite Hk. reflexivity.
Qed.

Lemma rewrite_simple_ext (en en' : rebuild_env) (s : simple) :
  kept_ext en en' -> rewrite_simple sol en' s = rewrite_simple sol en s.
Proof.
  intros H. destruct s; cbn [rewrite_simple]; try reflexivity.
  rewrite (kind_of_variable_ext en en' _ H). reflexivity.
Qed.

Lemma map_rewrite_simple_ext (en en' : rebuild_env) (l : list simple) :
  kept_ext en en' ->
  map (rewrite_simple sol en') l = map (rewrite_simple sol en) l.
Proof.
  intros H. apply map_ext. intros s. exact (rewrite_simple_ext en en' s H).
Qed.

Lemma poison_argument_ext (en en' : rebuild_env) (s : simple) :
  kept_ext en en' -> poison_argument en' s = poison_argument en s.
Proof.
  intros H. destruct s; cbn [poison_argument]; try reflexivity.
  rewrite (kind_of_variable_ext en en' _ H). reflexivity.
Qed.

Lemma simple_is_dead_ext (en en' : rebuild_env) (s : simple) :
  kept_ext en en' -> simple_is_dead sol en' s = simple_is_dead sol en s.
Proof.
  intros H. unfold simple_is_dead. destruct s; try reflexivity.
  rewrite (kind_of_variable_ext en en' _ H). reflexivity.
Qed.

Lemma rewrite_apply_cont_ext (en en' : rebuild_env) (ac : apply_cont) :
  kept_ext en en' ->
  rewrite_apply_cont sol en' ac = rewrite_apply_cont sol en ac.
Proof.
  intros H. pose proof H as (_ & _ & Hc). unfold rewrite_apply_cont.
  destruct (existsb _ _); [ reflexivity | ].
  rewrite (map_rewrite_simple_ext en en' _ H).
  destruct (Hc (ac_continuation ac)) as [E | (E & mask & E' & Hm)];
    rewrite E; [ reflexivity | ]. rewrite E', (filter_kept_true _ _ Hm).
  reflexivity.
Qed.

Lemma rebuild_exn_extra_args_ext (en en' : rebuild_env) (ap : apply_expr) :
  kept_ext en en' ->
  rebuild_exn_extra_args sol en' ap = rebuild_exn_extra_args sol en ap.
Proof.
  intros H. pose proof H as (_ & _ & Hc). unfold rebuild_exn_extra_args.
  rewrite (map_ext (fun '(s, kind) => (rewrite_simple sol en' s, kind))
             (fun '(s, kind) => (rewrite_simple sol en s, kind)))
    by (intros [s kind]; rewrite (rewrite_simple_ext en en' s H);
        reflexivity).
  destruct (Hc (ap_exn_continuation ap)) as [E | (E & mask & E' & Hm)];
    rewrite E; [ reflexivity | ].
  rewrite E', (filter_kept_true _ _ (tl_all_true mask Hm)). reflexivity.
Qed.

Lemma mask_arguments_ext (en en' : rebuild_env) (mask : list bool)
    (args : list simple) :
  kept_ext en en' -> mask_arguments en' mask args = mask_arguments en mask args.
Proof.
  intros H. revert mask. induction args as [ | a args IH]; intros mask;
    [ reflexivity | ].
  destruct mask as [ | keep mask]; cbn [mask_arguments]; rewrite IH;
    [ reflexivity | ].
  rewrite (poison_argument_ext en en' a H). reflexivity.
Qed.

Lemma rebuild_arguments_ext (en en' : rebuild_env) (ap : apply_expr) :
  kept_ext en en' ->
  rebuild_arguments F sol en' ap = rebuild_arguments F sol en ap.
Proof.
  intros H. unfold rebuild_arguments.
  destruct (ap_callee ap);
    [ apply mask_arguments_ext, H | apply mask_arguments_ext, H
    | apply map_rewrite_simple_ext, H ].
Qed.

Lemma make_apply_wrapper_ext (en en' : rebuild_env) (ap : apply_expr) :
  kept_ext en en' ->
  make_apply_wrapper ff types en' ap = make_apply_wrapper ff types en ap.
Proof.
  intros (_ & _ & Hc). unfold make_apply_wrapper.
  destruct (Hc (ap_continuation ap)) as [E | (E & mask & E' & Hm)];
    rewrite E; [ reflexivity | ]. rewrite E', Hm. reflexivity.
Qed.

Lemma rebuild_apply_ext (en en' : rebuild_env) (ap : apply_expr) :
  kept_ext en en' ->
  rebuild_apply F sol pdc ucids ff types en' ap
  = rebuild_apply F sol pdc ucids ff types en ap.
Proof.
  intros H. unfold rebuild_apply.
  rewrite (simple_is_dead_ext en en' _ H).
  rewrite (existsb_ext_eq _ (simple_is_dead sol en) _
             (fun s => simple_is_dead_ext en en' s H)).
  destruct (_ || _); [ reflexivity | ].
  rewrite (make_apply_wrapper_ext en en' _ H),
    (rebuild_arguments_ext en en' ap H),
    (rebuild_exn_extra_args_ext en en' ap H).
  reflexivity.
Qed.

Lemma get_args_with_kinds_ext (en en' : rebuild_env)
    (ds : list param_decision) (args : list simple) :
  kept_ext en en' ->
  get_args_with_kinds sol en' ds args = get_args_with_kinds sol en ds args.
Proof.
  intros H. unfold get_args_with_kinds. apply flat_map_ext.
  intros [arg d]. destruct d; [ | reflexivity ].
  rewrite (rewrite_simple_ext en en' arg H). reflexivity.
Qed.

Lemma make_apply_wrapper_cc_ext (en en' : rebuild_env) (ap : apply_expr)
    (fd : list (param_decision * flambda_kind)) :
  kept_ext en en' ->
  make_apply_wrapper_cc ff en' ap fd = make_apply_wrapper_cc ff en ap fd.
Proof.
  intros (_ & _ & Hc). unfold make_apply_wrapper_cc, apply_decisions.
  destruct (Hc (ap_continuation ap)) as [E | (E & mask & E' & Hm)];
    rewrite E; [ reflexivity | ]. rewrite E', (firstn_all_true mask _ Hm).
  reflexivity.
Qed.

Lemma rebuild_apply_cc_ext (en en' : rebuild_env) (ap : apply_expr) :
  kept_ext en en' ->
  rebuild_apply_cc F sol cc cds pdc ucids codes ff types en' ap
  = rebuild_apply_cc F sol cc cds pdc ucids codes ff types en ap.
Proof.
  intros H. unfold rebuild_apply_cc.
  destruct (apply_calling_convention_change _ _ _ _ _ _ ap);
    [ exact (rebuild_apply_ext en en' ap H) | ].
  rewrite (simple_is_dead_ext en en' _ H).
  rewrite (existsb_ext_eq _ (simple_is_dead sol en) _
             (fun s => simple_is_dead_ext en en' s H)).
  destruct (_ || _); [ reflexivity | ].
  rewrite (make_apply_wrapper_cc_ext en en' _ _ H),
    (rebuild_exn_extra_args_ext en en' ap H).
  erewrite (map_ext (fun '(args, decisions) =>
                       get_args_with_kinds sol en' decisions args));
    [ reflexivity | ].
  intros [args ds]. exact (get_args_with_kinds_ext en en' ds args H).
Qed.

Lemma rebuild_switch_ext (en en' : rebuild_env) (scrutinee : simple)
    (arms : list (Z * apply_cont)) :
  kept_ext en en' ->
  rebuild_switch sol en' scrutinee arms = rebuild_switch sol en scrutinee arms.
Proof.
  intros H. unfold rebuild_switch. cbv zeta.
  rewrite (rewrite_simple_ext en en' scrutinee H).
  assert (Ha : ∀ l : list (Z * apply_cont),
             flat_map
               (fun '(d, ac) =>
                  match rewrite_apply_cont sol en' ac with
                  | Some ac => [(d, ac)]
                  | None => []
                  end) l
             = flat_map
                 (fun '(d, ac) =>
                    match rewrite_apply_cont sol en ac with
                    | Some ac => [(d, ac)]
                    | None => []
                    end) l).
  { intros l. apply flat_map_ext. intros [d ac].
    rewrite (rewrite_apply_cont_ext en en' ac H). reflexivity. }
  rewrite Ha. reflexivity.
Qed.

Lemma rebuild_named_ext (en en' : rebuild_env) (x : variable) (d : named) :
  kept_ext en en' -> rebuild_named sol en' x d = rebuild_named sol en x d.
Proof.
  intros H.
  assert (Hf : ∀ base i fields,
             rebuild_fields sol en' base i fields
             = rebuild_fields sol en base i fields).
  { intros base i fields. revert i.
    induction fields as [ | s fields IH]; intros i; [ reflexivity | ].
    cbn [rebuild_fields]. rewrite IH, (rewrite_simple_ext en en' s H).
    reflexivity. }
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn [rebuild_named];
    rewrite ?Hf, ?(rewrite_simple_ext en en' _ H),
      ?(map_rewrite_simple_ext en en' _ H); reflexivity.
Qed.

Lemma rebuild_set_ext (en en' : rebuild_env) (bound : list node)
    (d : named) :
  kept_ext en en' -> rebuild_set sol en' bound d = rebuild_set sol en bound d.
Proof.
  intros H.
  assert (Hv : ∀ vs, rebuild_value_slots sol en' bound vs
                     = rebuild_value_slots sol en bound vs).
  { intros vs. unfold rebuild_value_slots. apply flat_map_ext.
    intros [w s]. rewrite (rewrite_simple_ext en en' s H). reflexivity. }
  destruct d; cbn [rebuild_set]; rewrite ?Hv; reflexivity.
Qed.

Lemma rebuild_fields_ext (en en' : rebuild_env) (base : node) (i : nat)
    (fields : list simple) :
  kept_ext en en' ->
  rebuild_fields sol en' base i fields = rebuild_fields sol en base i fields.
Proof.
  intros H. revert i.
  induction fields as [ | s fields IH]; intros i; [ reflexivity | ].
  cbn [rebuild_fields]. rewrite IH, (rewrite_simple_ext en en' s H).
  reflexivity.
Qed.

Lemma rebuild_static_const_ext (en en' : rebuild_env) (sym : symbol)
    (const : static_const) :
  kept_ext en en' ->
  rebuild_static_const sol en' sym const
  = rebuild_static_const sol en sym const.
Proof.
  intros H.
  assert (Hv : ∀ vs bound, rebuild_value_slots sol en' bound vs
                           = rebuild_value_slots sol en bound vs).
  { intros vs bound. unfold rebuild_value_slots. apply flat_map_ext.
    intros [w s]. rewrite (rewrite_simple_ext en en' s H). reflexivity. }
  destruct const; cbn [rebuild_static_const];
    rewrite ?Hv, ?(rebuild_fields_ext en en' _ _ _ H),
      ?(map_rewrite_simple_ext en en' _ H); try reflexivity.
  unfold rewrite_or_variable. destruct contents; try reflexivity.
  rewrite (kind_of_variable_ext en en' _ H). reflexivity.
Qed.

Lemma rebuild_cc_ext :
  (∀ e : expr, ∀ en en' : rebuild_env,
     kept_ext en en' -> rx en' e = rx en e)
  ∧ (∀ h : continuation_handler, ∀ (en en' : rebuild_env) (dc : bool)
       (mask : list bool),
       kept_ext en en' -> rh en' dc mask h = rh en dc mask h).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH en en' H. pose proof H as (Hk & Hp & _).
    cbn [rebuild_expr_cc].
    assert (Hpp : is_pending_projection en' x d
                  = is_pending_projection en x d)
      by (unfold is_pending_projection; rewrite Hp; reflexivity).
    rewrite Hpp. rewrite Hp.
    rewrite !(IH _ _ (kept_ext_bind_variables_then _ _ _ _ H)).
    unfold bind_variables.
    rewrite !(IH _ _ (kept_ext_bind_variables_then _ _ _ _ H)).
    rewrite (rebuild_named_ext en en' x d H), !(rebuild_set_ext en en' _ _ H).
    reflexivity.
  - intros bindings body _ IH en en' H. cbn [rebuild_expr_cc].
    unfold bind_variables.
    rewrite (IH _ _ (kept_ext_bind_variables_then _ _ _ _ H)).
    f_equal. apply flat_map_ext. intros b.
    destruct b as [id c | id | sym const]; cbn [rebuild_binding_cc];
      try reflexivity.
    destruct (static_const_is_used _ _ _); [ | reflexivity ].
    rewrite (rebuild_static_const_ext en en' sym const H). reflexivity.
  - intros k h body IHh IH en en' H. cbn [rebuild_expr_cc]. cbv zeta.
    rewrite (IH _ _ (kept_ext_bind_continuations _ _ _ H)).
    rewrite (IHh en en' true _ H). reflexivity.
  - intros handlers body IHh IH en en' H. cbn [rebuild_expr_cc]. cbv zeta.
    match goal with
    | |- context [bind_continuations en' ?b] =>
      pose proof (kept_ext_bind_continuations _ _ b H) as H'
    end.
    rewrite (IH _ _ H'). f_equal.
    apply map_ext_in. intros [k h] Hin. f_equal.
    exact (IHh k h Hin _ _ false _ H').
  - intros ap en en' H. cbn [rebuild_expr_cc].
    exact (rebuild_apply_cc_ext en en' ap H).
  - intros ac en en' H. cbn [rebuild_expr_cc]. unfold rebuild_apply_cont.
    rewrite (rewrite_apply_cont_ext en en' ac H). reflexivity.
  - intros scrutinee arms en en' H. cbn [rebuild_expr_cc].
    exact (rebuild_switch_ext en en' scrutinee arms H).
  - intros en en' _. reflexivity.
  - intros params metadata handler IH en en' dc mask H.
    cbn [rebuild_handler_cc]. unfold bind_variables.
    rewrite (IH _ _ (kept_ext_bind_variables_then _ _ _ _ H)).
    reflexivity.
Qed.

(* Code whose decisions keep every result: its body is rebuilt as the
   body of code that keeps its calling convention. *)
Lemma rebuild_code_cc_results_kept (id : code_id) (params : list variable)
    (my_closure : variable) (ret exn : continuation)
    (metadata : code_metadata) (body : expr)
    (pds rds : list param_decision) :
  code_calling_convention_change sol cc cds ucids id metadata
  = Changing_calling_convention pds rds ->
  forallb is_kept rds = true ->
  rebuild_code_cc F sol cc cds pdc ucids codes ff types id
    (Code params my_closure ret exn metadata body)
  = Code (filter_kept (map is_kept pds) params) my_closure ret exn
      (changed_code_metadata_with types id metadata pds rds)
      (if existsb (fun '(x, kind) => is_dead_var sol x kind)
            ((my_closure, Value)
             :: with_kinds params (unarize (cm_params_arity metadata)))
       then Invalid
       else
         rx (bind_variables empty_env
               ((my_closure, Value)
                :: with_kinds params (unarize (cm_params_arity metadata))))
           body).
Proof.
  intros Hch Hk. cbn [rebuild_code_cc]. rewrite Hch. cbv zeta.
  destruct (existsb _ _); [ reflexivity | ].
  f_equal. apply (proj1 rebuild_cc_ext). unfold bind_variables.
  split; [ reflexivity | split; [ reflexivity | ] ].
  intros k.
  cbn [bind_variables_then bind_continuations FlambdaReaperRebuild.env_conts
       empty_env app].
  rewrite lookup_cons.
  destruct (Pos.eqb k ret); [ right | left; reflexivity ].
  split; [ reflexivity | ]. exists (map is_kept rds).
  split; [ reflexivity | ].
  clear Hch. induction rds as [ | rd rds IH]; [ reflexivity | ].
  cbn in Hk |- *. apply andb_true_iff in Hk as [-> Hk]. exact (IH Hk).
Qed.

End Ext.

(* ======================================================================== *)
(* The induction over the first rebuild                                     *)
(* ======================================================================== *)

(* The arguments that the first rebuild gives a call of code that changes
   its calling convention, with the decisions [pds] of its parameters. *)
Definition changed_args (sol : solution) (en : rebuild_env)
    (ap : apply_expr) (pds : list param_decision) : list simple :=
  flat_map (map fst)
    (map (fun '(args, decisions) => get_args_with_kinds sol en decisions args)
       (combine (group_by_parameter (ap_args_arity ap) (ap_args ap))
          (group_by_parameter (ap_args_arity ap) pds))).

(* The call with the return arity [ar]. *)
Definition with_return_arity (ap : apply_expr) (ar : arity) : apply_expr :=
  {| ap_callee := ap_callee ap;
     ap_call_kind := ap_call_kind ap;
     ap_args := ap_args ap;
     ap_continuation := ap_continuation ap;
     ap_exn_continuation := ap_exn_continuation ap;
     ap_exn_extra_args := ap_exn_extra_args ap;
     ap_args_arity := ap_args_arity ap;
     ap_return_arity := ar |}.

(* The traversal of a call reads of its return arity the number of its
   results only. *)
Lemma traverse_apply_return_arity (env : traverse_env) (ap : apply_expr)
    (ar : arity) (a : acc) :
  length (unarize (ap_return_arity ap)) = length (unarize ar) ->
  traverse_apply env (with_return_arity ap ar) a = traverse_apply env ap a.
Proof.
  intros H. unfold traverse_apply. cbn [with_return_arity ap_return_arity].
  rewrite <- H. reflexivity.
Qed.

Section InductionCc.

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
(* A call whose callee changes its calling convention: its decisions keep
   every result, of the number of the results of the call, and the
   arguments it gives are the first arguments of the call. *)
Hypothesis Hchanged : ∀ en ap pds rds,
  apply_calling_convention_change F sol cc cdeps ucids codes ap
  = Changing_calling_convention pds rds ->
  args_cond ap = true ->
  forallb is_kept rds = true
  ∧ length (unarize (arity_of_decisions rds))
    = length (unarize (ap_return_arity ap))
  ∧ Forall2 (arg_le AP) (changed_args sol en ap pds)
      (firstn (length (changed_args sol en ap pds)) (ap_args ap)).

Local Abbreviation rb := (rebuild_expr_cc F sol cc cdeps pdc ucids codes ff
  None).
Local Abbreviation rh := (rebuild_handler_cc F sol cc cdeps pdc ucids codes ff
  None).
Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

Lemma call_kind_kept_rel_cc (ck1 ck : call_kind) :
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

Lemma stepped_alone_cc (r : list (node * node)) (a1 a a' : acc) :
  sim r a1 a -> grows a a' -> stepped r a1 r a1 a'.
Proof.
  intros Hs Hg. apply stepped_same; [ | lia ].
  eapply sim_grow; [ exact Hs | exact Hg ].
Qed.

Lemma stepped_then_cc (r r' : list (node * node)) (a1 a1' a' : acc) :
  (∃ r', stepped r a1 r' a1' a') -> ∃ r', stepped r a1 r' a1' a'.
Proof. exact (fun H => H). Qed.

(* What the induction carries for a term [e]. *)
Definition step_expr_cc (e : expr) : Prop :=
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

Definition step_handler_cc (h : continuation_handler) : Prop :=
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


Lemma named_cases_cc (kind : flambda_kind) (d : named) :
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

Lemma rebuild_let_other_cc (en : rebuild_env) (x : variable)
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

Lemma rebuild_let_closure_cc (en : rebuild_env) (x : variable)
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

Lemma rebuild_apply_plain_cc (en : rebuild_env) (ap : apply_expr) :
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
Lemma make_apply_wrapper_cc_none (en : rebuild_env) (ap : apply_expr)
    (rds : list param_decision) (kinds : list flambda_kind) :
  call_conts_kept (rconts en) ap = true -> forallb is_kept rds = true ->
  make_apply_wrapper_cc ff en ap (combine rds kinds) = Apply ap.
Proof.
  intros Hk Hr. unfold make_apply_wrapper_cc, apply_decisions. cbv zeta.
  assert (Hm : firstn (length (combine rds kinds))
                 (match lookup (ap_continuation ap) (rconts en) with
                  | Some mask => mask
                  | None => []
                  end ++ repeat true (length (combine rds kinds)))
               = repeat true (length (combine rds kinds))).
  { unfold call_conts_kept in Hk. apply andb_true_iff in Hk as [Hk _].
    destruct (lookup (ap_continuation ap) (rconts en)) as [mask | ];
      [ | cbn [app]; apply firstn_all_true_repeat;
          [ apply forallb_repeat_true | rewrite repeat_length; lia ] ].
    apply firstn_all_true_repeat;
      [ rewrite forallb_app, Hk; apply forallb_repeat_true
      | rewrite length_app, repeat_length; lia ]. }
  rewrite Hm.
  assert (Hf : ∀ (l : list param_decision) (ks : list flambda_kind),
             forallb is_kept l = true ->
             forallb
               (fun '(keep, (decision, _)) => Bool.eqb keep (is_kept decision))
               (combine (repeat true (length (combine l ks))) (combine l ks))
             = true).
  { induction l as [ | d l IH]; intros ks H; [ reflexivity | ].
    destruct ks as [ | k ks]; [ reflexivity | ].
    cbn in H |- *. apply andb_true_iff in H as [Hd H].
    rewrite Hd. cbn. exact (IH ks H). }
  rewrite (Hf rds kinds Hr). reflexivity.
Qed.

Lemma changing_known_arity (ap : apply_expr) (pds rds : list param_decision) :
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

Lemma value_used_cc (x : variable) (kind : flambda_kind) :
  value_or_naked kind = true -> is_var_used sol x kind = true ->
  s_has_usage sol (Node_variable x) = true.
Proof. destruct kind; cbn; auto; discriminate. Qed.

Lemma value_source_cc (x : variable) (kind : flambda_kind) :
  value_or_naked kind = true -> is_dead_var sol x kind = false ->
  s_has_source sol (Node_variable x) = true.
Proof.
  destruct kind; cbn; intros Hv H; try discriminate Hv;
    apply negb_false_iff in H; exact H.
Qed.

Lemma step_fold_handlers_cc (env1 env : traverse_env)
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

Lemma step_traverse_cc :
  (∀ e, plain_expr e = true -> step_expr_cc e)
  ∧ (∀ h, plain_handler h = true -> step_handler_cc h).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> step_expr_cc e)
           (fun h => plain_handler h = true -> step_handler_cc h)).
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
    destruct (named_cases_cc kind d Hn)
      as [(slot & f & id & vs & -> & Hvn) | (Hnc & Hns)].
    + rewrite (rebuild_let_closure_cc en x kind slot f id vs body Hpr)
        in Henv |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r.
        apply (stepped_alone_cc r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- cbn [traverse free_continuations_of_expr] in Henv |- *.
           cbn in Hd. rewrite (value_used_cc x kind Hvn Eused) in Hd.
           cbn in Hd. rewrite andb_true_r in Hd.
           pose proof (step_closure sol AP cds1 cds r a1 a env1 env en x slot
                         f id vs (set_closure_nodes F (Node_variable x)) Hs
                         (er_slots _ _ _ _ _ _ Henv) (Hcode id Hd)
                         (value_source_cc x kind Hvn Edead)) as Hs1.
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
    + rewrite (rebuild_let_other_cc en x kind d body Hpr Hnc Hns) in Henv |- *.
      destruct (is_dead_var sol x kind) eqn:Edead.
      * cbn [traverse]. exists r.
        apply (stepped_alone_cc r a1 a); [ exact Hs | ].
        eapply grows_trans; [ apply grows_traverse_named | exact Gb ].
      * destruct (is_var_used sol x kind) eqn:Eused.
        -- cbn [traverse free_continuations_of_expr] in Henv |- *.
           assert (Hbox : ∀ bn args, d = Prim (Unary (Box_number bn)) args ->
                     s_field_used sol (Node_variable x) (Field_boxed_number bn)
                     = true).
           { intros bn args ->. cbn in Hn, Hd.
             rewrite (value_used_cc x kind Hn Eused) in Hd. exact Hd. }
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
    destruct (step_fold_handlers_cc env1' env' (rconts en')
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
    change (rb en (Apply ap))
      with (rebuild_apply_cc F sol cc cdeps pdc ucids codes ff None en ap)
      in Henv |- *.
    unfold rebuild_apply_cc in Henv |- *.
    destruct (apply_calling_convention_change F sol cc cdeps ucids codes ap)
      as [ | pds rds] eqn:Ech.
    + destruct (rebuild_apply_plain_cc en ap Hkept) as [E | E];
        rewrite E in Henv |- *; cbn [traverse] in Hinc |- *.
      * exists r. apply (stepped_alone_cc r a1 a);
          [ exact Hs | apply grows_traverse_apply ].
      * cbn [free_continuations_of_expr] in Henv.
        apply (step_apply sol AP cds1 cds _ (rconts en) en r a1 a env1 env ap
                 _ Hs Henv eq_refl);
          cbn [ap_callee ap_args_arity ap_continuation
               ap_exn_continuation ap_return_arity
               ap_exn_extra_args ap_args ap_call_kind];
          try reflexivity.
        -- left. reflexivity.
        -- right. left. reflexivity.
        -- exact Hkept.
        -- exact (Hargs en ap Ech Hco).
        -- rewrite Hpres, Hucids. apply call_kind_kept_rel_cc. exact Hck.
    + destruct (Hchanged en ap pds rds Ech Hco) as (Hrk & Hlen & Hargs1).
      destruct (_ || _); cbn [traverse] in Hinc |- *.
      * exists r. apply (stepped_alone_cc r a1 a);
          [ exact Hs | apply grows_traverse_apply ].
      * rewrite make_apply_wrapper_cc_none in Henv |- * by assumption.
        cbn [traverse free_continuations_of_expr ap_continuation
             ap_exn_continuation] in Henv |- *.
        match goal with
        | |- context [traverse_apply env1 ?ap1 a1] =>
          rewrite <- (traverse_apply_return_arity env1 ap1 (ap_return_arity ap)
                        a1 Hlen)
        end.
        apply (step_apply_le sol AP cds1 cds _ (rconts en) en r a1 a env1 env
                 ap _ Hs Henv eq_refl);
          cbn [with_return_arity ap_callee ap_args_arity ap_continuation
               ap_exn_continuation ap_return_arity
               ap_exn_extra_args ap_args ap_call_kind];
          try reflexivity.
        -- left. reflexivity.
        -- right. left. reflexivity.
        -- exact Hkept.
        -- exact (changing_known_arity ap pds rds Ech).
        -- exact Hargs1.
        -- rewrite Hpres, Hucids. apply call_kind_kept_rel_cc. exact Hck.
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
    + exists r. apply (stepped_alone_cc r a1 a);
        [ exact Hs | apply grows_apply_cont_deps ].
  - (* Switch *)
    intros s arms _ en env1 env r a1 a Hpr Hpl Hs Henv Hpres Hucids Hinc _.
    change (rb en (Switch s arms)) with (rebuild_switch sol en s arms)
      in Henv |- *.
    unfold rebuild_switch in Henv |- *.
    destruct (Keyed.is_empty _) eqn:E;
      cbn [traverse free_continuations_of_expr] in Henv, Hinc |- *.
    + exists r. apply (stepped_alone_cc r a1 a);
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
    cbn [rebuild_handler_cc traverse_handler free_continuations_of_handler]
      in Henv, Hinc |- *.
    destruct (dc && existsb _ _).
    + exists r. apply (stepped_alone_cc r a1 a); [ exact Hs | ].
      exact (proj1 grows_traverse hb Hp env a).
    + exact (IH Hp (bind_variables en _) env1 env r a1 a eq_refl Hpl Hs Henv
               Hpres Hucids Hinc Hco).
Qed.

End InductionCc.

(* ======================================================================== *)
(* The code                                                                 *)
(* ======================================================================== *)

Lemma in_combine_firstn_l {A B : Type} (k : nat) :
  ∀ (l : list A) (l' : list B) (x : A) (y : B),
    (x, y) ∈ combine (firstn k l) l' -> (x, y) ∈ combine l l'.
Proof.
  induction k as [ | k IH]; intros l l' x y H; [ destruct H | ].
  destruct l as [ | a l]; [ destruct H | ].
  destruct l' as [ | b l']; [ destruct H | ].
  cbn [firstn combine] in H |- *. destruct H as [H | H];
    [ left; exact H | right; exact (IH l l' x y H) ].
Qed.

Lemma in_combine_firstn_r {A B : Type} (k : nat) :
  ∀ (l : list A) (l' : list B) (x : A) (y : B),
    (x, y) ∈ combine l (firstn k l') -> (x, y) ∈ combine l l'.
Proof.
  induction k as [ | k IH]; intros l l' x y H;
    [ destruct l; destruct H | ].
  destruct l as [ | a l]; [ destruct H | ].
  destruct l' as [ | b l']; [ destruct H | ].
  cbn [firstn combine] in H |- *. destruct H as [H | H];
    [ left; exact H | right; exact (IH l l' x y H) ].
Qed.

(* The aliases of the parameters of the body of code: those of the first
   rebuilt unit, of the first parameters, renamed, are those of the unit
   (FlambdaReaperUnboxingRefinesWithin15SimProofs.step_code_params_le, for
   any number of first parameters). *)
Lemma step_code_params_firstn (sol : solution) (AP : node -> Prop)
    (X1 X : finite_map code_dep) (r : list (node * node)) (a1 a : acc)
    (my_closure : variable) (params : list variable) (k : nat)
    (cd1 cd : code_dep) :
  sim sol AP X1 X r a1 a -> cd_le r cd1 cd ->
  all_below (acc_next a1) (cd_nodes cd1) ->
  sim sol AP X1 X r
    (add_facts
       (Fact_alias (Node_variable my_closure) (cd_my_closure cd1)
        :: map (fun '(p, arg) => Fact_alias (Node_variable p) arg)
             (combine (firstn k params) (cd_params cd1)))
       a1)
    (add_facts
       (Fact_alias (Node_variable my_closure) (cd_my_closure cd)
        :: map (fun '(p, arg) => Fact_alias (Node_variable p) arg)
             (combine params (cd_params cd)))
       a).
Proof.
  intros Hs (Hp & Hm & _) Hb.
  pose proof (sim_keys _ _ _ _ _ _ _ Hs) as Hk.
  apply (sim_add_in sol AP X1 X); [ exact Hs | ]. intros g [<- | Hg].
  - split.
    + left. cbn [rename_fact map_fact].
      rewrite renamed_variable' by exact Hk. rewrite Hm. reflexivity.
    + intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]];
        [ exact I | ].
      apply Hb. unfold cd_nodes. apply in_or_app. right. left. reflexivity.
  - apply in_map_iff in Hg as ([p arg1] & <- & Hin). split.
    + right. apply in_map_iff. exists (p, renamed r arg1).
      cbn [rename_fact map_fact]. rewrite renamed_variable' by exact Hk.
      split; [ reflexivity | ].
      apply (in_combine_firstn_r (length (cd_params cd1))).
      rewrite <- Hp. apply in_combine_map.
      exact (in_combine_firstn_l k _ _ _ _ Hin).
    + intros x Hx. cbn in Hx. destruct Hx as [<- | [<- | []]];
        [ exact I | ].
      apply Hb. unfold cd_nodes. apply in_or_app. left.
      exact (in_combine_r _ _ _ _ Hin).
Qed.

Section BindingsCc.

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
  forallb is_kept rds = true
  ∧ length (unarize (arity_of_decisions rds))
    = length (unarize (ap_return_arity ap))
  ∧ Forall2 (arg_le AP) (changed_args sol en ap pds)
      (firstn (length (changed_args sol en ap pds)) (ap_args ap)).

Local Abbreviation rb := (rebuild_expr_cc F sol cc cdeps pdc ucids codes ff
  None).
Local Abbreviation sim := (sim sol AP cds1 cds).
Local Abbreviation stepped := (stepped sol AP cds1 cds).

(* Code that keeps its calling convention, or whose decisions keep its
   first parameters, delete the others, and keep every result. *)
Definition kept_results_code (id : code_id) (params : list variable)
    (md : code_metadata) : Prop :=
  code_calling_convention_change sol cc cdeps ucids id md
  = Not_changing_calling_convention
  ∨ ∃ (ks : list flambda_kind) (m : nat) (rds : list param_decision),
      code_calling_convention_change sol cc cdeps ucids id md
      = Changing_calling_convention (map Keep ks ++ repeat Delete m) rds
      ∧ forallb is_kept rds = true
      ∧ (length params <= length ks + m)%nat
      ∧ length rds = length (unarize (cm_result_arity md)).

(* The code deps of the two runs give code as many results. *)
Definition cds_ret : Prop :=
  ∀ id cd1 cd, lookup id cds1 = Some cd1 -> lookup id cds = Some cd ->
    length (cd_return cd1) = length (cd_return cd).

Lemma rebuild_code_cc_body (id : code_id) (params : list variable)
    (mc : variable) (ret exn : continuation) (md : code_metadata)
    (body : expr) :
  kept_results_code id params md ->
  ∃ (k : nat) (md1 : code_metadata),
    rebuild_code_cc F sol cc cdeps pdc ucids codes ff None id
      (Code params mc ret exn md body)
    = Code (firstn k params) mc ret exn md1
        (if existsb (fun '(x, kind) => is_dead_var sol x kind)
              ((mc, Value)
               :: with_kinds params (unarize (cm_params_arity md)))
         then Invalid
         else
           rb (bind_variables empty_env
                 ((mc, Value)
                  :: with_kinds params (unarize (cm_params_arity md))))
             body).
Proof.
  intros [Hch | (ks & m & rds & Hch & Hk & Hl & _)].
  - exists (length params). eexists. rewrite firstn_all.
    cbn [rebuild_code_cc]. rewrite Hch. reflexivity.
  - exists (length ks). eexists.
    rewrite (rebuild_code_cc_results_kept F sol cc cdeps pdc ucids codes ff
               None id params mc ret exn md body _ rds Hch Hk).
    rewrite kept_mask, filter_kept_prefix by exact Hl. reflexivity.
Qed.

Lemma step_traverse_code_cc (env1 env : traverse_env)
    (r : list (node * node)) (a1 a : acc) (id : code_id)
    (params : list variable) (mc : variable) (ret exn : continuation)
    (md : code_metadata) (body : expr) :
  kept_results_code id params md ->
  plain_expr body = true ->
  plain_rebuild_expr F sol pdc pres ucids prepared [] body = true ->
  sim r a1 a -> cds_le r (acc_next a1) cds1 cds -> cds_ret ->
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
  destruct (rebuild_code_cc_body id params mc ret exn md body Hkr)
    as (k & md1 & ->).
  cbn [traverse_code] in Hinc |- *.
  rewrite (sim_cds1 _ _ _ _ _ _ _ Hs), (sim_cds _ _ _ _ _ _ _ Hs) in *.
  destruct (lookup id cds1) as [cd1 | ] eqn:L1; [ | contradiction ].
  destruct (Hcds id cd1 L1) as [(cd & L0 & Hle) Bcd].
  rewrite L0 in Hinc |- *.
  pose proof (Hret id cd1 cd L1 L0) as Hlen.
  pose proof Hle as (_ & _ & Hr & Hx & _).
  rewrite Hlen, firstn_all in Hr.
  set (b1 := add_facts _ a1). set (b := add_facts _ a) in Hinc |- *.
  assert (Hs1 : sim r b1 b)
    by exact (step_code_params_firstn sol AP cds1 cds r a1 a mc params k cd1
                cd Hs Hle Bcd).
  destruct (existsb _ _).
  - cbn [traverse]. exists r. apply stepped_same; [ | cbn; lia ].
    eapply sim_grow; [ exact Hs1 | ]. exact (proj1 grows_traverse body Hpl _ _).
  - destruct (proj1 (step_traverse_cc F sol pdc pres ucids prepared ff cc
                       cdeps codes cds1 cds Lfin AP args_cond Hacc Hcode Hargs
                       Hchanged)
                body Hpl
                (bind_variables empty_env
                   ((mc, Value) :: with_kinds params
                                     (unarize (cm_params_arity md))))
                (code_env env1 id ret exn cd1)
                (code_env env id ret exn cd) r b1 b eq_refl
                Hpr Hs1) as (r' & S).
    + constructor; cbn [code_env FlambdaReaperTraversal.env_conts
                        env_current_code_id env_should_preserve_direct_calls
                        env_value_slots_to_keep env_unit_code_ids].
      * intros c Hc. cbn [bind_variables bind_variables_then
                          FlambdaReaperRebuild.env_conts empty_env app].
        rewrite !lookup_cons.
        destruct (Pos.eqb c exn); [ | destruct (Pos.eqb c ret) ].
        -- cbn. split; [ rewrite Hx; reflexivity | ].
           intros n [<- | []]. apply Bcd. unfold cd_nodes.
           apply in_or_app. right. right. apply in_or_app. right. left.
           reflexivity.
        -- cbn. split; [ exact Hr | ].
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

Lemma step_traverse_bindings_cc (env1 env : traverse_env)
    (bs : list static_binding) :
  ∀ (r : list (node * node)) (a1 a : acc),
    sim r a1 a -> cds_le r (acc_next a1) cds1 cds -> cds_ret ->
    forallb plain_binding bs = true ->
    (∀ id c, Bind_code id c ∈ bs ->
       plain_rebuild_expr F sol pdc pres ucids prepared [] (code_body c)
       = true) ->
    (∀ id params mc ret exn md body,
       Bind_code id (Code params mc ret exn md body) ∈ bs ->
       kept_results_code id params md) ->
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
    intros r a1 a Hs Hcds Hret Hpl Hpr Hkr Hused Hcob Henv Hinc.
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
    assert (Hkr' : ∀ id params mc ret exn md body,
              Bind_code id (Code params mc ret exn md body) ∈ bs ->
              kept_results_code id params md)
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
        destruct (step_traverse_code_cc env1 env r a1 a id params mc ret exn
                    md body
                    (Hkr id params mc ret exn md body (or_introl eq_refl))
                    Hb (Hpr _ _ (or_introl eq_refl)) Hs Hcds Hret
                    (Hused _ _ (or_introl eq_refl) Eu) Henv)
          as (r1 & (Hs1 & He1 & Hk1)).
        { eapply incl_tran; [ apply grows_facts, Hrest | exact Hinc ]. }
        { exact (Hcob _ _ (or_introl eq_refl)). }
        destruct (IH r1 _ _ Hs1 (cds_le_ext _ _ _ _ _ _ He1 Hk1 Hcds) Hret
                    Hpl Hpr' Hkr' Hused' Hcob' Henv Hinc) as (r2 & S2).
        exists r2. eapply stepped_trans; [ | exact S2 ].
        split; [ exact Hs1 | split; [ exact He1 | exact Hk1 ] ].
      * cbn [traverse_binding] in Hinc |- *.
        exact (IH r a1 _ (sim_grow _ _ _ _ _ _ _ _ Hs
                            (grows_traverse_code env id c a Hb))
                 Hcds Hret Hpl Hpr' Hkr' Hused' Hcob' Henv Hinc).
    + cbn [rbind_cc traverse_binding] in Hinc |- *.
      exact (IH r a1 a Hs Hcds Hret Hpl Hpr' Hkr' Hused' Hcob' Henv Hinc).
Qed.

End BindingsCc.

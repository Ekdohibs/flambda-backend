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

(* The rebuilds keep code with no free continuation
   (FlambdaReaperUnboxingRefinesWithin17UnderProofs.code_kclosed).

   Each rebuild makes, of a term, one whose free continuations are among
   those of the term, and whose code, where that of the term has no free
   continuation, has none ([kept_by]): a [Let] adds or removes none; a
   non-recursive [Let_cont] that the rebuild removes binds a continuation
   that its rebuilt body does not apply; a call keeps its continuations,
   and the wrapper it may return to is bound around it and applies the
   continuation of the call; an [Apply_cont] and the arms of a [Switch]
   keep theirs; code keeps its return and exception continuations. Proved
   of the rebuild with changes of calling convention
   ([rebuild_cc_kept], so [first_rebuild_kclosed]) and of the rebuild with
   unboxing ([rebuild_u_kept], so [second_rebuild_kclosed]). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec FlambdaBindersProofs
  FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithin17UnderProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs.
Import ListNotations.

(* ======================================================================== *)
(* Terms rebuilt                                                            *)
(* ======================================================================== *)

(* The free continuations of [e'] are among those of [e], and the code of
   [e'] has no free continuation where that of [e] has none. *)
Definition kept_by (e e' : expr) : Prop :=
  (∀ k : continuation,
     among k (free_continuations_of_expr e') = true ->
     among k (free_continuations_of_expr e) = true)
  ∧ (code_kclosed e = true -> code_kclosed e' = true).

Definition hkept_by (h h' : continuation_handler) : Prop :=
  (∀ k : continuation,
     among k (free_continuations_of_handler h') = true ->
     among k (free_continuations_of_handler h) = true)
  ∧ (handler_code_kclosed h = true -> handler_code_kclosed h' = true).

Lemma kept_by_refl (e : expr) : kept_by e e.
Proof. split; intros; assumption. Qed.

Lemma kept_by_invalid (e : expr) : kept_by e Invalid.
Proof. split; [ intros k H; discriminate H | intros _; reflexivity ]. Qed.

Lemma kept_by_let (e : expr) (x : variable) (kind : flambda_kind)
    (d : named) (b : expr) :
  kept_by e b -> kept_by e (Let x kind d b).
Proof. intros H. exact H. Qed.

Lemma kept_by_let_src (e : expr) (x : variable) (kind : flambda_kind)
    (d : named) (body : expr) :
  kept_by body e -> kept_by (Let x kind d body) e.
Proof. intros H. exact H. Qed.

Lemma kept_by_handler (params params' : list variable)
    (metadata metadata' : handler_metadata) (b b' : expr) :
  kept_by b b' ->
  hkept_by (Handler params metadata b) (Handler params' metadata' b').
Proof. intros H. exact H. Qed.

(* A call that keeps the continuations of the call. *)
Lemma kept_by_apply (ap ap' : apply_expr) :
  ap_continuation ap' = ap_continuation ap ->
  ap_exn_continuation ap' = ap_exn_continuation ap ->
  kept_by (Apply ap) (Apply ap').
Proof.
  intros Hk Hx. split; [ | intros _; reflexivity ].
  intros k. cbn [free_continuations_of_expr]. rewrite Hk, Hx. exact id.
Qed.

(* The same call returning to a wrapper bound around it, which applies the
   continuation of the call, or is [Invalid]. *)
Lemma kept_by_wrapper (ap ap' : apply_expr) (k0 : continuation)
    (params : list variable) (metadata : handler_metadata) (b : expr) :
  ap_continuation ap' = ap_continuation ap ->
  ap_exn_continuation ap' = ap_exn_continuation ap ->
  (∀ k : continuation,
     among k (free_continuations_of_expr b) = true ->
     k = ap_continuation ap) ->
  code_kclosed b = true ->
  kept_by (Apply ap)
    (Let_cont_non_recursive k0 (Handler params metadata b)
       (Apply (with_continuation ap' k0))).
Proof.
  intros Hk Hx Hb Hbc. split.
  - intros k H.
    cbn [free_continuations_of_expr free_continuations_of_handler
         with_continuation ap_continuation ap_exn_continuation] in H.
    rewrite among_app, among_without in H.
    apply orb_true_iff in H as [H | H].
    + rewrite (Hb k H). cbn [free_continuations_of_expr].
      rewrite among_cons, Pos.eqb_refl. reflexivity.
    + apply andb_true_iff in H as [H1 H2].
      apply among_In in H1. apply negb_true_iff in H2.
      cbn [free_continuations_of_expr]. apply among_In.
      destruct H1 as [<- | [<- | []]].
      * exfalso. rewrite among_cons, Pos.eqb_refl in H2. discriminate H2.
      * right. left. symmetry. exact Hx.
  - intros _. cbn [code_kclosed handler_code_kclosed]. rewrite Hbc.
    reflexivity.
Qed.

Lemma ac_conts_wrapper (k : continuation) (args : list simple) :
  ∀ k' : continuation,
    among k'
      (free_continuations_of_expr
         (Apply_cont {| ac_continuation := k; ac_args := args;
                        ac_trap_action := None |}))
    = true ->
    k' = k.
Proof.
  intros k'. cbn. rewrite orb_false_r. intros H. apply Pos.eqb_eq, H.
Qed.

Lemma invalid_conts (k : continuation) :
  ∀ k' : continuation,
    among k' (free_continuations_of_expr Invalid) = true -> k' = k.
Proof. intros k' H. discriminate H. Qed.

(* An [Apply_cont] that keeps its continuation and its trap action. *)
Lemma kept_by_apply_cont (ac ac' : apply_cont) :
  ac_continuation ac' = ac_continuation ac ->
  ac_trap_action ac' = ac_trap_action ac ->
  kept_by (Apply_cont ac) (Apply_cont ac').
Proof.
  intros Hk Ht. split; [ | intros _; reflexivity ].
  intros k. cbn [free_continuations_of_expr]. unfold apply_cont_continuations.
  rewrite Hk, Ht. exact id.
Qed.

(* The arms of a [Switch], each kept with the continuations of its action
   or removed. *)
Lemma kept_by_switch (scrutinee scrutinee' : simple)
    (arms : list (Z * apply_cont))
    (f : apply_cont -> option apply_cont) :
  (∀ ac ac', f ac = Some ac' ->
     apply_cont_continuations ac' = apply_cont_continuations ac) ->
  kept_by (Switch scrutinee arms)
    (Switch scrutinee'
       (flat_map
          (fun '(d, ac) =>
             match f ac with
             | Some ac' => [(d, ac')]
             | None => []
             end)
          (Keyed.compact Z.eqb arms))).
Proof.
  intros Hf. split; [ | intros _; reflexivity ].
  intros k. cbn [free_continuations_of_expr]. rewrite !among_In.
  intros Hk. apply in_flat_map in Hk as ([d ac'] & Hin & Hk).
  apply in_flat_map in Hin as ([d0 ac] & Hin & Hin').
  destruct (f ac) as [ac0 | ] eqn:Hfa; [ | destruct Hin' ].
  destruct Hin' as [Heq | []]. injection Heq as <- <-.
  apply in_flat_map. exists (d0, ac).
  split; [ | cbn [snd]; rewrite <- (Hf ac ac0 Hfa); exact Hk ].
  apply (proj1 (keyed_in_compact Z.eqb z_eqb_decides_equality d0 ac arms))
    in Hin.
  exact (keyed_lookup_in Z.eqb z_eqb_decides_equality d0 ac arms Hin).
Qed.

(* Code rebuilt in its body. *)
Lemma kept_by_code (params params' : list variable) (my_closure : variable)
    (ret exn : continuation) (metadata metadata' : code_metadata)
    (body body' : expr) :
  kept_by body body' ->
  (∀ k : continuation,
     among k
       (free_continuations_of_code
          (Code params' my_closure ret exn metadata' body'))
     = true ->
     among k
       (free_continuations_of_code
          (Code params my_closure ret exn metadata body))
     = true)
  ∧ (code_is_kclosed (Code params my_closure ret exn metadata body) = true ->
     code_is_kclosed (Code params' my_closure ret exn metadata' body')
     = true).
Proof.
  intros [Hk Hc]. cbn [free_continuations_of_code code_is_kclosed].
  split.
  - intros k. rewrite !among_without. intros [H1 H2]%andb_true_iff.
    rewrite (Hk k H1), H2. reflexivity.
  - rewrite !without_empty, !andb_true_iff, !all_among_iff.
    intros [Ha Hb]. split; [ | exact (Hc Hb) ].
    intros k H. exact (Ha k (Hk k H)).
Qed.

(* A group of static bindings rebuilt one by one, each as a list. *)
Lemma kept_by_bindings (rb : static_binding -> list static_binding)
    (bindings : list static_binding) :
  (∀ b b', b ∈ bindings -> b' ∈ rb b ->
     (∀ k : continuation,
        among k (free_continuations_of_binding b') = true ->
        among k (free_continuations_of_binding b) = true)
     ∧ (binding_code_kclosed b = true -> binding_code_kclosed b' = true)) ->
  (∀ k : continuation,
     among k (flat_map free_continuations_of_binding (flat_map rb bindings))
     = true ->
     among k (flat_map free_continuations_of_binding bindings) = true)
  ∧ (forallb binding_code_kclosed bindings = true ->
     forallb binding_code_kclosed (flat_map rb bindings) = true).
Proof.
  intros Hb. split.
  - intros k. rewrite !among_In. intros Hk.
    apply in_flat_map in Hk as (b' & Hin & Hk).
    apply in_flat_map in Hin as (b & Hb0 & Hb').
    apply in_flat_map. exists b. split; [ exact Hb0 | ].
    apply among_In. apply (proj1 (Hb b b' Hb0 Hb')). apply among_In, Hk.
  - rewrite !forallb_forall. intros H b' Hin.
    apply in_flat_map in Hin as (b & Hb0 & Hb').
    exact (proj2 (Hb b b' Hb0 Hb') (H b Hb0)).
Qed.

Lemma kept_by_let_static (bindings bindings' : list static_binding)
    (body body' : expr) :
  (∀ k : continuation,
     among k (flat_map free_continuations_of_binding bindings') = true ->
     among k (flat_map free_continuations_of_binding bindings) = true) ->
  (forallb binding_code_kclosed bindings = true ->
   forallb binding_code_kclosed bindings' = true) ->
  kept_by body body' ->
  kept_by (Let_static bindings body) (Let_static bindings' body').
Proof.
  intros Hk Hc [Hbk Hbc]. split.
  - intros k. cbn [free_continuations_of_expr]. rewrite !among_app.
    intros [H | H]%orb_true_iff; [ rewrite (Hk k H) | rewrite (Hbk k H) ];
      [ reflexivity | apply orb_true_r ].
  - cbn [code_kclosed]. rewrite !andb_true_iff. intros [H1 H2].
    exact (conj (Hc H1) (Hbc H2)).
Qed.

(* A non-recursive [Let_cont], kept or removed where its rebuilt body does
   not apply its continuation. *)
Lemma kept_by_let_cont (k0 : continuation) (h h' : continuation_handler)
    (body body' : expr) :
  hkept_by h h' -> kept_by body body' ->
  kept_by (Let_cont_non_recursive k0 h body)
    (if among k0 (free_continuations_of_expr body')
     then Let_cont_non_recursive k0 h' body'
     else body').
Proof.
  intros [Hhk Hhc] [Hbk Hbc].
  destruct (among k0 (free_continuations_of_expr body')) eqn:Hk0.
  - split.
    + intros k. cbn [free_continuations_of_expr].
      rewrite !among_app, !among_without.
      intros [H | H]%orb_true_iff; [ rewrite (Hhk k H); reflexivity | ].
      apply andb_true_iff in H as [H1 H2]. rewrite (Hbk k H1), H2.
      apply orb_true_r.
    + cbn [code_kclosed]. rewrite !andb_true_iff. intros [H1 H2].
      exact (conj (Hhc H1) (Hbc H2)).
  - split.
    + intros k H. cbn [free_continuations_of_expr].
      rewrite among_app, among_without, (Hbk k H).
      destruct (among k [k0]) eqn:Hkk; [ | apply orb_true_r ].
      exfalso. cbn in Hkk. rewrite orb_false_r in Hkk.
      apply Pos.eqb_eq in Hkk. subst k. rewrite H in Hk0. discriminate.
    + cbn [code_kclosed]. intros [_ H]%andb_true_iff. exact (Hbc H).
Qed.

Lemma kept_by_let_cont_rec
    (handlers : list (continuation * continuation_handler))
    (f : continuation -> continuation_handler -> continuation_handler)
    (body body' : expr) :
  (∀ k h, (k, h) ∈ handlers -> hkept_by h (f k h)) ->
  kept_by body body' ->
  kept_by (Let_cont_recursive handlers body)
    (Let_cont_recursive (map (fun '(k, h) => (k, f k h)) handlers) body').
Proof.
  intros Hh [Hbk Hbc]. split.
  - intros k. cbn [free_continuations_of_expr].
    rewrite !among_without, !among_app.
    assert (Hfst : map fst (map (fun '(k, h) => (k, f k h)) handlers)
                   = map fst handlers).
    { rewrite map_map. apply map_ext. intros [k' h']. reflexivity. }
    rewrite Hfst. intros [H1 H2]%andb_true_iff. rewrite H2, andb_true_r.
    apply orb_true_iff in H1 as [H1 | H1]; [ | rewrite (Hbk k H1);
                                              apply orb_true_r ].
    apply orb_true_iff. left. rewrite among_In in H1 |- *.
    apply in_flat_map in H1 as ([k' h'] & Hin & Hk).
    apply in_map_iff in Hin as ([k'' h''] & Heq & Hin).
    injection Heq as <- <-.
    apply in_flat_map. exists (k'', h''). split; [ exact Hin | ].
    apply among_In. apply (proj1 (Hh k'' h'' Hin)). apply among_In, Hk.
  - cbn [code_kclosed]. rewrite !andb_true_iff, !forallb_forall.
    intros [H1 H2]. split; [ | exact (Hbc H2) ].
    intros [k h] Hin. apply in_map_iff in Hin as ([k' h'] & Heq & Hin).
    injection Heq as <- <-. exact (proj2 (Hh k' h' Hin) (H1 _ Hin)).
Qed.

(* ======================================================================== *)
(* The rebuild with changes of calling convention                           *)
(* ======================================================================== *)

Lemma rewrite_apply_cont_conts (sol : solution) (en : rebuild_env)
    (ac ac' : apply_cont) :
  rewrite_apply_cont sol en ac = Some ac' ->
  apply_cont_continuations ac' = apply_cont_continuations ac.
Proof.
  unfold rewrite_apply_cont. destruct (existsb _ _); [ discriminate | ].
  intros [= <-]. reflexivity.
Qed.

Lemma rebuild_apply_cont_kept (sol : solution) (en : rebuild_env)
    (ac : apply_cont) :
  kept_by (Apply_cont ac) (rebuild_apply_cont sol en ac).
Proof.
  unfold rebuild_apply_cont.
  destruct (rewrite_apply_cont sol en ac) as [ac' | ] eqn:H;
    [ | apply kept_by_invalid ].
  split; [ | intros _; reflexivity ].
  intros k. cbn [free_continuations_of_expr].
  rewrite (rewrite_apply_cont_conts sol en ac ac' H). exact id.
Qed.

Lemma rebuild_switch_kept (sol : solution) (en : rebuild_env)
    (scrutinee : simple) (arms : list (Z * apply_cont)) :
  kept_by (Switch scrutinee arms) (rebuild_switch sol en scrutinee arms).
Proof.
  unfold rebuild_switch. cbv zeta.
  destruct (Keyed.is_empty _); [ apply kept_by_invalid | ].
  apply (kept_by_switch scrutinee _ arms (rewrite_apply_cont sol en)).
  exact (rewrite_apply_cont_conts sol en).
Qed.

Section Cc.

Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable pdc : bool.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable ff : positive.
Variable types : subkinds_rewriting.

Abbreviation rx := (rebuild_expr_cc F sol cannot_change code_deps pdc
  unit_code_ids codes ff types).
Abbreviation rh := (rebuild_handler_cc F sol cannot_change code_deps pdc
  unit_code_ids codes ff types).

Lemma rebuild_apply_plain_kept (en : rebuild_env) (ap : apply_expr) :
  kept_by (Apply ap)
    (rebuild_apply F sol pdc unit_code_ids ff types en ap).
Proof.
  unfold rebuild_apply, make_apply_wrapper.
  destruct (_ || _); [ apply kept_by_invalid | ].
  cbn [ap_continuation].
  destruct (lookup (ap_continuation ap) (env_conts en)) as [mask | ];
    [ destruct (forallb _ mask) | ];
    first [ apply kept_by_apply; reflexivity
          | apply kept_by_wrapper; [ reflexivity | reflexivity
                                   | apply ac_conts_wrapper
                                   | reflexivity ] ].
Qed.

Lemma rebuild_apply_cc_kept (en : rebuild_env) (ap : apply_expr) :
  kept_by (Apply ap)
    (rebuild_apply_cc F sol cannot_change code_deps pdc unit_code_ids codes
       ff types en ap).
Proof.
  unfold rebuild_apply_cc.
  destruct (apply_calling_convention_change _ _ _ _ _ _ ap);
    [ apply rebuild_apply_plain_kept | ].
  destruct (_ || _); [ apply kept_by_invalid | ].
  unfold make_apply_wrapper_cc. cbv zeta. cbn [ap_continuation].
  destruct (forallb _ _);
    first [ apply kept_by_apply; reflexivity
          | apply kept_by_wrapper; [ reflexivity | reflexivity
                                   | apply ac_conts_wrapper
                                   | reflexivity ] ].
Qed.

Lemma rebuild_code_cc_kept (id : code_id) (c : code) :
  (∀ en : rebuild_env, kept_by (code_body c) (rx en (code_body c))) ->
  (∀ k : continuation,
     among k
       (free_continuations_of_code
          (rebuild_code_cc F sol cannot_change code_deps pdc unit_code_ids
             codes ff types id c))
     = true ->
     among k (free_continuations_of_code c) = true)
  ∧ (code_is_kclosed c = true ->
     code_is_kclosed
       (rebuild_code_cc F sol cannot_change code_deps pdc unit_code_ids codes
          ff types id c)
     = true).
Proof.
  destruct c as [params my_closure ret exn metadata body]. cbn [code_body].
  intros IH. cbn [rebuild_code_cc]. cbv zeta.
  assert (Hb : ∀ (b : bool) (en : rebuild_env),
             kept_by body (if b then Invalid else rx en body))
    by (intros [ | ] en; [ apply kept_by_invalid | apply IH ]).
  destruct (code_calling_convention_change _ _ _ _ _ _);
    apply kept_by_code; apply Hb.
Qed.

Lemma rebuild_cc_kept :
  (∀ e : expr, ∀ en : rebuild_env, kept_by e (rx en e))
  ∧ (∀ h : continuation_handler, ∀ (en : rebuild_env) (dc : bool)
       (mask : list bool),
       hkept_by h (rh en dc mask h)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH en. apply kept_by_let_src.
    cbn [rebuild_expr_cc]. cbv zeta.
    destruct (is_pending_projection _ x d);
      [ apply kept_by_let, IH | ].
    destruct d;
      repeat match goal with
             | |- context [if ?b then _ else _] => destruct b
             end;
      first [ apply kept_by_invalid | apply kept_by_let, IH | apply IH ].
  - intros bindings body IHc IH en. cbn [rebuild_expr_cc].
    apply kept_by_let_static; [ | | apply IH ];
      refine (proj1 (kept_by_bindings _ bindings _)) ||
      refine (proj2 (kept_by_bindings _ bindings _));
      intros b b' Hin Hb';
      destruct b as [id c | id | s const]; cbn [rebuild_binding_cc] in Hb';
      try (destruct (is_code_id_used sol id));
      try (destruct (static_const_is_used sol s const));
      destruct Hb' as [<- | []] || destruct Hb';
      first [ exact (rebuild_code_cc_kept id c (IHc id c Hin))
            | split; [ intros k H; discriminate H | reflexivity ]
            | split; [ exact (fun k H => H) | exact (fun H => H) ] ].
  - intros k h body IHh IH en. cbn [rebuild_expr_cc]. cbv zeta.
    apply kept_by_let_cont; [ apply IHh | apply IH ].
  - intros handlers body IHh IH en. cbn [rebuild_expr_cc]. cbv zeta.
    apply kept_by_let_cont_rec; [ | apply IH ].
    intros k h Hin. apply (IHh k h Hin).
  - intros ap en. cbn [rebuild_expr_cc]. apply rebuild_apply_cc_kept.
  - intros ac en. cbn [rebuild_expr_cc]. apply rebuild_apply_cont_kept.
  - intros scrutinee arms en. cbn [rebuild_expr_cc].
    apply rebuild_switch_kept.
  - intros en. apply kept_by_refl.
  - intros params metadata handler IH en dc mask. cbn [rebuild_handler_cc].
    apply kept_by_handler. destruct (dc && _);
      [ apply kept_by_invalid | apply IH ].
Qed.

End Cc.

(* ======================================================================== *)
(* The rebuild with unboxing                                                *)
(* ======================================================================== *)

Lemma fold_lets_kept {A : Type} (g : expr -> A -> expr) (e : expr) :
  (∀ (b : expr) (a : A), kept_by e b -> kept_by e (g b a)) ->
  ∀ (l : list A) (b : expr), kept_by e b -> kept_by e (List.fold_left g l b).
Proof.
  intros Hg l. induction l as [ | a l IH]; intros b Hb; [ exact Hb | ].
  cbn [List.fold_left]. apply IH, Hg, Hb.
Qed.

Lemma fold_opt_kept {A : Type} (g : option expr -> A -> option expr)
    (e : expr) :
  (∀ (acc : option expr) (a : A) (b' : expr),
     g acc a = Some b' ->
     (∀ b0 : expr, acc = Some b0 -> kept_by e b0) -> kept_by e b') ->
  ∀ (l : list A) (acc : option expr) (b' : expr),
    List.fold_left g l acc = Some b' ->
    (∀ b0 : expr, acc = Some b0 -> kept_by e b0) -> kept_by e b'.
Proof.
  intros Hg l. induction l as [ | a l IH]; intros acc b' H Hacc;
    cbn [List.fold_left] in H; [ exact (Hacc b' H) | ].
  apply (IH (g acc a) b' H). intros b0 Hb0. exact (Hg acc a b0 Hb0 Hacc).
Qed.

Ltac destruct_some H :=
  repeat match type of H with
         | context [match ?x with _ => _ end] =>
           destruct x; cbv beta iota in H; try discriminate H
         end.

Lemma bind_fields_kept (u u' : unboxed_field) (b e e' : expr) :
  bind_fields u u' b = Some e' -> kept_by e b -> kept_by e e'.
Proof.
  unfold bind_fields.
  destruct (unboxed_field_pairs Value u u'); [ | discriminate ].
  intros [= <-] Hb. apply fold_lets_kept; [ | exact Hb ].
  intros b0 [[y y'] kind] H. apply kept_by_let, H.
Qed.

Lemma bind_field_to_simple_kept (u : unboxed_field) (kind : flambda_kind)
    (s : simple) (b e e' : expr) :
  bind_field_to_simple u kind s b = Some e' -> kept_by e b -> kept_by e e'.
Proof.
  destruct u; cbn [bind_field_to_simple]; [ | discriminate ].
  intros [= <-] Hb. apply kept_by_let, Hb.
Qed.

Ltac kept_leaf H :=
  first [ injection H as <-; first [ assumption | apply kept_by_let;
                                                  assumption ]
        | eapply bind_fields_kept; [ exact H | assumption ]
        | eapply bind_field_to_simple_kept; [ exact H | assumption ] ].

Section U.

Variable fixed : bool.
Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable pdc : bool.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable M : list (node * unboxed_fields).
Variable ff : positive.
Variable changed : list (node * closure_repr).
Variable types : subkinds_rewriting.

Abbreviation rx := (rebuild_expr_u fixed F sol cannot_change code_deps pdc
  unit_code_ids codes M ff changed types).
Abbreviation rh := (rebuild_handler_u fixed F sol cannot_change code_deps pdc
  unit_code_ids codes M ff changed types).

Lemma bind_block_fields_kept (en : rebuild_env) (tag : Z)
    (args : list simple) (to_bind : unboxed_fields) (b e e' : expr) :
  bind_block_fields M en tag args to_bind b = Some e' ->
  kept_by e b -> kept_by e e'.
Proof.
  intros H Hb. unfold bind_block_fields in H.
  refine (fold_opt_kept _ e _ to_bind (Some b) e' H _);
    [ | intros b0 [= <-]; exact Hb ].
  intros acc [f u] b' Hs Hacc.
  destruct acc as [body | ]; [ | discriminate Hs ].
  specialize (Hacc body eq_refl). cbv beta iota zeta in Hs.
  destruct_some Hs; kept_leaf Hs.
Qed.

Lemma bind_boxed_number_field_kept (bn : boxable_number) (contents : simple)
    (to_bind : unboxed_fields) (b e e' : expr) :
  bind_boxed_number_field bn contents to_bind b = Some e' ->
  kept_by e b -> kept_by e e'.
Proof.
  intros H Hb. unfold bind_boxed_number_field in H.
  refine (fold_opt_kept _ e _ to_bind (Some b) e' H _);
    [ | intros b0 [= <-]; exact Hb ].
  intros acc [f u] b' Hs Hacc.
  destruct acc as [body | ]; [ | discriminate Hs ].
  specialize (Hacc body eq_refl). cbv beta iota zeta in Hs.
  destruct_some Hs; kept_leaf Hs.
Qed.

Lemma bind_closure_fields_kept (vs : list (value_slot * simple))
    (to_bind : unboxed_fields) (b e e' : expr) :
  bind_closure_fields M vs to_bind b = Some e' ->
  kept_by e b -> kept_by e e'.
Proof.
  intros H Hb. unfold bind_closure_fields in H.
  refine (fold_opt_kept _ e _ to_bind (Some b) e' H _);
    [ | intros b0 [= <-]; exact Hb ].
  intros acc [f u] b' Hs Hacc.
  destruct acc as [body | ]; [ | discriminate Hs ].
  specialize (Hacc body eq_refl). cbv beta iota zeta in Hs.
  destruct_some Hs; kept_leaf Hs.
Qed.

Lemma load_unboxed_field_kept (f : field) (arg : simple)
    (to_bind : unboxed_fields) (b e e' : expr) :
  load_unboxed_field M changed f arg to_bind b = Some e' ->
  kept_by e b -> kept_by e e'.
Proof.
  intros H Hb. unfold load_unboxed_field in H.
  destruct_some H; try kept_leaf H.
  injection H as <-. apply fold_lets_kept; [ | exact Hb ].
  intros b0 [[y slot] kind] Hb0. apply kept_by_let, Hb0.
Qed.

Lemma rebuild_unboxed_binding_kept (en : rebuild_env)
    (to_bind : unboxed_fields) (d : named) (b e : expr) :
  kept_by e b -> kept_by e (rebuild_unboxed_binding M changed en to_bind d b).
Proof.
  intros Hb. unfold rebuild_unboxed_binding. cbv zeta.
  match goal with
  | |- context [match ?r with Some _ => _ | None => Invalid end] =>
    destruct r as [e' | ] eqn:H; [ | apply kept_by_invalid ]
  end.
  destruct_some H;
    first [ kept_leaf H
          | exact (bind_block_fields_kept _ _ _ _ _ _ _ H Hb)
          | exact (bind_boxed_number_field_kept _ _ _ _ _ _ H Hb)
          | exact (load_unboxed_field_kept _ _ _ _ _ _ H Hb) ].
Qed.

Lemma rebuild_let_u_kept (en : rebuild_env) (x : variable)
    (kind : flambda_kind) (d : named) (b e : expr) :
  kept_by e b -> kept_by e (rebuild_let_u sol M changed en x kind d b).
Proof.
  intros Hb. unfold rebuild_let_u.
  repeat match goal with
         | |- context [match ?x with _ => _ end] => destruct x
         end;
    first [ apply kept_by_invalid | apply kept_by_let, Hb ].
Qed.

Lemma rebuild_changed_binding_kept (en : rebuild_env) (repr : closure_repr)
    (x : variable) (kind : flambda_kind) (d : named) (b e : expr) :
  kept_by e b ->
  kept_by e (rebuild_changed_binding sol M changed en repr x kind d b).
Proof.
  intros Hb. unfold rebuild_changed_binding.
  destruct d; first [ apply kept_by_let, Hb | apply rebuild_let_u_kept, Hb ].
Qed.

Lemma rebuild_unboxed_set_kept (bound : list variable)
    (vs : list (value_slot * simple)) (b e : expr) :
  kept_by e b -> kept_by e (rebuild_unboxed_set sol M bound vs b).
Proof.
  intros Hb. unfold rebuild_unboxed_set.
  match goal with
  | |- context [match ?r with Some _ => _ | None => Invalid end] =>
    destruct r as [e' | ] eqn:H; [ | apply kept_by_invalid ]
  end.
  refine (fold_opt_kept _ e _ bound (Some b) e' H _);
    [ | intros b0 [= <-]; exact Hb ].
  intros acc y b' Hs Hacc.
  destruct acc as [body | ]; [ | discriminate Hs ].
  specialize (Hacc body eq_refl). cbv beta iota zeta in Hs.
  destruct_some Hs;
    first [ injection Hs as <-; exact Hacc
          | exact (bind_closure_fields_kept _ _ _ _ _ Hs Hacc) ].
Qed.

Lemma rewrite_apply_cont_u_conts (en : unbox_env) (ac ac' : apply_cont) :
  rewrite_apply_cont_u sol M en ac = Some ac' ->
  apply_cont_continuations ac' = apply_cont_continuations ac.
Proof.
  unfold rewrite_apply_cont_u. intros H. destruct_some H.
  injection H as <-. reflexivity.
Qed.

Lemma rebuild_apply_cont_u_kept (en : unbox_env) (ac : apply_cont) :
  kept_by (Apply_cont ac) (rebuild_apply_cont_u sol M en ac).
Proof.
  unfold rebuild_apply_cont_u.
  destruct (rewrite_apply_cont_u sol M en ac) as [ac' | ] eqn:H;
    [ | apply kept_by_invalid ].
  split; [ | intros _; reflexivity ].
  intros k. cbn [free_continuations_of_expr].
  rewrite (rewrite_apply_cont_u_conts en ac ac' H). exact id.
Qed.

Lemma rebuild_switch_u_kept (en : unbox_env) (scrutinee : simple)
    (arms : list (Z * apply_cont)) :
  kept_by (Switch scrutinee arms) (rebuild_switch_u sol M en scrutinee arms).
Proof.
  unfold rebuild_switch_u. cbv zeta.
  destruct (Keyed.is_empty _); [ apply kept_by_invalid | ].
  apply (kept_by_switch scrutinee _ arms (rewrite_apply_cont_u sol M en)).
  exact (rewrite_apply_cont_u_conts en).
Qed.

Lemma make_apply_wrapper_u_kept (ws : list param_subkind) (en : unbox_env)
    (ap ap' : apply_expr) (fd : list (decision * flambda_kind))
    (nr : bool) :
  ap_continuation ap' = ap_continuation ap ->
  ap_exn_continuation ap' = ap_exn_continuation ap ->
  kept_by (Apply ap) (make_apply_wrapper_u fixed ff types ws en ap' fd nr).
Proof.
  intros Hk Hx. unfold make_apply_wrapper_u. cbv zeta.
  assert (Hw : ∀ (params : list variable) (md : handler_metadata)
                 (b : expr),
             (∀ k : continuation,
                among k (free_continuations_of_expr b) = true ->
                k = ap_continuation ap) ->
             code_kclosed b = true ->
             kept_by (Apply ap)
               (Let_cont_non_recursive ff (Handler params md b)
                  (Apply (with_continuation ap' ff))))
    by (intros params md b Hb Hbc;
        exact (kept_by_wrapper ap ap' ff params md b Hk Hx Hb Hbc)).
  destruct (fixed && nr);
    [ apply Hw; [ apply invalid_conts | reflexivity ] | ].
  destruct (wrapper_args_u _ _ _) as [args | ];
    [ destruct (args_are_params _ _);
      [ apply kept_by_apply; assumption | ]
    | apply Hw; [ apply invalid_conts | reflexivity ] ].
  apply Hw; [ | reflexivity ].
  intros k H. rewrite (ac_conts_wrapper _ _ k H). exact Hk.
Qed.

Lemma rebuild_apply_u_kept (en : unbox_env) (ap : apply_expr) :
  kept_by (Apply ap)
    (rebuild_apply_u fixed F sol cannot_change code_deps pdc unit_code_ids
       codes M ff types en ap).
Proof.
  unfold rebuild_apply_u.
  destruct (_ || _); [ apply kept_by_invalid | ].
  destruct (rebuild_exn_extra_args_u _ _ _); [ | apply kept_by_invalid ].
  destruct (apply_change_u _ _ _ _ _ _ _ ap).
  - destruct (unboxed_of _ _); [ apply kept_by_invalid | ].
    apply make_apply_wrapper_u_kept; reflexivity.
  - cbv zeta.
    destruct (apply_my_closure_u _ _ _ _ _ _ _ ap) as [fields | ];
      cbv beta iota;
      [ destruct (unboxed_args M fields (ap_callee ap)) as [fc | ];
        [ | apply kept_by_invalid ] | ];
      (destruct (all_some _) as [groups | ]; [ | apply kept_by_invalid ]);
      apply make_apply_wrapper_u_kept; reflexivity.
Qed.

Lemma rebuild_code_u_kept (id : code_id) (c : code) :
  (∀ en : unbox_env, kept_by (code_body c) (rx en (code_body c))) ->
  (∀ k : continuation,
     among k
       (free_continuations_of_code
          (rebuild_code_u fixed F sol cannot_change code_deps pdc
             unit_code_ids codes M ff changed types id c))
     = true ->
     among k (free_continuations_of_code c) = true)
  ∧ (code_is_kclosed c = true ->
     code_is_kclosed
       (rebuild_code_u fixed F sol cannot_change code_deps pdc unit_code_ids
          codes M ff changed types id c)
     = true).
Proof.
  destruct c as [params my_closure ret exn metadata body]. cbn [code_body].
  intros IH. cbn [rebuild_code_u]. cbv zeta.
  assert (Hb : ∀ (b : bool) (en : unbox_env),
             kept_by body (if b then Invalid else rx en body))
    by (intros [ | ] en; [ apply kept_by_invalid | apply IH ]).
  destruct (code_change_u _ _ _ _ _ id metadata);
    apply kept_by_code; apply Hb.
Qed.

Lemma rebuild_u_kept :
  (∀ e : expr, ∀ en : unbox_env, kept_by e (rx en e))
  ∧ (∀ h : continuation_handler, ∀ (en : unbox_env) (dc : bool)
       (ds : list decision),
       hkept_by h (rh en dc ds h)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH en. apply kept_by_let_src.
    cbn [rebuild_expr_u]. cbv zeta.
    destruct (is_pending_projection _ x d);
      [ destruct (ue_drop_projections en); [ apply IH | apply kept_by_let, IH ]
      | ].
    destruct d;
      repeat match goal with
             | |- context [if ?b then _ else _] => destruct b
             | |- context [match unboxed_of_node ?M ?n with _ => _ end] =>
               destruct (unboxed_of_node M n)
             | |- context [match changed_of_node ?c ?n with _ => _ end] =>
               destruct (changed_of_node c n)
             end;
      first [ apply kept_by_invalid | apply kept_by_let, IH | apply IH
            | apply rebuild_unboxed_set_kept, IH
            | apply rebuild_unboxed_binding_kept, IH
            | apply rebuild_changed_binding_kept, IH
            | apply rebuild_let_u_kept, IH ].
  - intros bindings body IHc IH en. cbn [rebuild_expr_u].
    assert (Hbs : ∀ b b', b ∈ bindings ->
                    b' ∈ rebuild_binding_u fixed F sol cannot_change
                           code_deps pdc unit_code_ids codes M ff changed
                           types en b ->
                    (∀ k : continuation,
                       among k (free_continuations_of_binding b') = true ->
                       among k (free_continuations_of_binding b) = true)
                    ∧ (binding_code_kclosed b = true ->
                       binding_code_kclosed b' = true)).
    { intros b b' Hin Hb'.
      destruct b as [id c | id | s const]; cbn [rebuild_binding_u] in Hb'.
      - destruct (is_code_id_used sol id);
          destruct Hb' as [<- | []];
          [ exact (rebuild_code_u_kept id c (IHc id c Hin)) | ].
        split; [ intros k H; discriminate H | reflexivity ].
      - destruct Hb' as [<- | []].
        split; [ exact (fun k H => H) | exact (fun H => H) ].
      - destruct_some Hb'; try destruct Hb' as [<- | []]; try destruct Hb';
          (split; [ intros k H; discriminate H | reflexivity ]). }
    apply kept_by_let_static; [ | | apply IH ];
      [ exact (proj1 (kept_by_bindings _ bindings Hbs))
      | exact (proj2 (kept_by_bindings _ bindings Hbs)) ].
  - intros k h body IHh IH en. cbn [rebuild_expr_u]. cbv zeta.
    apply kept_by_let_cont; [ apply IHh | apply IH ].
  - intros handlers body IHh IH en. cbn [rebuild_expr_u]. cbv zeta.
    apply kept_by_let_cont_rec; [ | apply IH ].
    intros k h Hin. apply (IHh k h Hin).
  - intros ap en. cbn [rebuild_expr_u]. apply rebuild_apply_u_kept.
  - intros ac en. cbn [rebuild_expr_u]. apply rebuild_apply_cont_u_kept.
  - intros scrutinee arms en. cbn [rebuild_expr_u].
    apply rebuild_switch_u_kept.
  - intros en. apply kept_by_refl.
  - intros params metadata handler IH en dc ds. cbn [rebuild_handler_u].
    apply kept_by_handler. destruct (dc && _);
      [ apply kept_by_invalid | apply IH ].
Qed.

End U.

(* ======================================================================== *)
(* The rebuilt units                                                        *)
(* ======================================================================== *)

Lemma first_rebuild_kclosed (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (pdc : bool) :
  code_closed e = true ->
  code_kclosed (first_rebuild flag u e T cannot_change pdc) = true.
Proof.
  intros H.
  unfold first_rebuild, rebuild_unit_cc_from_tables, rebuild_unit_cc.
  exact (proj2 (proj1 (rebuild_cc_kept _ _ _ _ _ _ _ _ _) e empty_env)
           (proj1 code_closed_kclosed e H)).
Qed.

Lemma rebuild_unbox_mode_kclosed (fixed : bool) (is_local : field -> bool)
    (F : facts) (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (pdc : bool) (e : expr) :
  code_closed e = true ->
  code_kclosed
    (rebuild_unit_unbox_repr_mode fixed is_local F T cannot_change code_deps
       dominated to_unbox tcr pdc e)
  = true.
Proof.
  intros H. unfold rebuild_unit_unbox_repr_mode.
  destruct (unit_unboxed_fields F T dominated to_unbox e).
  exact (proj2 (proj1 (rebuild_u_kept _ _ _ _ _ _ _ _ _ _ _ _) e
                  empty_unbox_env)
           (proj1 code_closed_kclosed e H)).
Qed.

Lemma second_rebuild_kclosed (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (e : expr) :
  code_closed e = true ->
  code_kclosed
    (rebuild_unit_unbox_fixed F T cannot_change code_deps dominated to_unbox
       pdc e)
  = true.
Proof.
  intros H. exact (rebuild_unbox_mode_kclosed true _ F T cannot_change
                     code_deps dominated to_unbox [] pdc e H).
Qed.

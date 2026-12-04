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

(* The proofs of FlambdaReaperUnboxingRefinesWithin20KeptSpec.v. Nothing
   here needs review.

   [kept_positions_from_nth]: by induction on the mask, the [i]-th element
   kept is at the position that the map from [kept_positions_from k j]
   gives [j + i], offset by [k]. The facts that the witness of known arity
   and the widget of a call of known arity add are read off their
   definitions ([known_witness_params], [known_widget_args] and their
   converses); a parameter (an argument) at position [i] in the first run
   is the [i]-th kept, renamed, so at the position that the map moves [i]
   to in the unit. The example is computed: the least tables by
   [check_least_sound], each premise of
   [cc_positions_auto_ret_wk_refines_observably] that is a test by
   [vm_compute]. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveModel FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec FlambdaReaperRebuildSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec
  FlambdaReaperUnboxingRefinesWithin20FrameSpec
  FlambdaReaperUnboxingRefinesWithin20KeptSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin17Proofs.
Import ListNotations.


Lemma indexed_nth_iff {A : Type} (l : list A) (i : nat) (x : A) :
  (i, x) ∈ indexed l <-> nth_error l i = Some x.
Proof.
  split; [ | apply FlambdaReaperFlowProofs.indexed_nth ].
  assert (H : ∀ (k : nat) (l0 : list A),
            (i, x) ∈ combine (seq k (length l0)) l0 ->
            (k <= i)%nat ∧ nth_error l0 (i - k) = Some x).
  { intros k l0. revert k.
    induction l0 as [ | y l0 IH]; intros k Hin; [ destruct Hin | ].
    cbn [length seq combine] in Hin. destruct Hin as [E | Hin].
    - injection E as <- <-. rewrite Nat.sub_diag. split; [ lia | ].
      reflexivity.
    - destruct (IH (S k) Hin) as [Hk Hn]. split; [ lia | ].
      replace (i - k)%nat with (S (i - S k)) by lia. exact Hn. }
  unfold indexed. intros Hin. destruct (H 0%nat l Hin) as [_ Hn].
  rewrite Nat.sub_0_r in Hn. exact Hn.
Qed.

Lemma kept_positions_from_nth {A : Type} (mask : list bool) :
  ∀ (k j : nat) (l : list A) (i : nat) (y : A),
    length mask = length l ->
    nth_error (filter_kept mask l) i = Some y ->
    ∃ m : nat,
      find (fun p => Nat.eqb (fst p) (j + i)) (kept_positions_from k j mask)
      = Some (j + i, k + m)%nat
      ∧ nth_error l m = Some y.
Proof.
  induction mask as [ | keep mask IH]; intros k j l i y Hlen Hn.
  - destruct l; [ destruct i; discriminate Hn | discriminate Hlen ].
  - destruct l as [ | y0 l]; [ discriminate Hlen | ].
    cbn [length] in Hlen. injection Hlen as Hlen.
    destruct keep; cbn [filter_kept kept_positions_from] in Hn |- *.
    + destruct i as [ | i].
      * cbn in Hn. injection Hn as <-. exists 0%nat.
        rewrite !Nat.add_0_r. cbn [find fst]. rewrite Nat.eqb_refl.
        split; reflexivity.
      * cbn [nth_error] in Hn.
        destruct (IH (S k) (S j) l i y Hlen Hn) as (m & Hf & Hm).
        exists (S m). cbn [find fst].
        replace (Nat.eqb j (j + S i)) with false
          by (symmetry; apply Nat.eqb_neq; lia).
        replace (j + S i)%nat with (S j + i)%nat by lia.
        replace (k + S m)%nat with (S k + m)%nat by lia.
        split; [ exact Hf | exact Hm ].
    + destruct (IH (S k) j l i y Hlen Hn) as (m & Hf & Hm).
      exists (S m). replace (k + S m)%nat with (S k + m)%nat by lia.
      split; [ exact Hf | exact Hm ].
Qed.

Lemma kept_positions_nth' {A : Type} (mask : list bool) (l : list A)
    (i : nat) (y : A) :
  length mask = length l ->
  nth_error (filter_kept mask l) i = Some y ->
  ∃ m : nat,
    find (fun p => Nat.eqb (fst p) i) (kept_positions mask) = Some (i, m)
    ∧ nth_error l m = Some y.
Proof.
  intros Hl Hn. exact (kept_positions_from_nth mask 0 0 l i y Hl Hn).
Qed.

Theorem kept_positions_nth : kept_positions_nth_statement.
Proof.
  intros mask l i y Hl Hn.
  exact (kept_positions_from_nth mask 0 0 l i y Hl Hn).
Qed.

Lemma moved_kept (pm : position_map) (b w : node) (mask : list bool)
    (i m : nat) :
  find (fun q => node_eqb (fst q) b) pm = Some (w, kept_positions mask) ->
  find (fun p => Nat.eqb (fst p) i) (kept_positions mask) = Some (i, m) ->
  moved pm b i = m.
Proof. intros H1 H2. unfold moved. rewrite H1, H2. reflexivity. Qed.

Lemma known_witness_params (id : code_id) (ps rs : list node) (exn : node)
    (a : acc) (b : node) (i : nat) (p : node) :
  Fact_parameter b i p
  ∈ acc_facts (snd (create_known_arity_call_witness id ps rs exn a)) ->
  Fact_parameter b i p ∈ acc_facts a
  ∨ (b = Node_made (acc_next a) ∧ (i, p) ∈ indexed ps).
Proof.
  unfold create_known_arity_call_witness, fresh, add_facts.
  cbn [fst snd acc_facts acc_next]. intros H.
  apply in_app_or in H as [H | H]; [ | left; exact H ].
  apply in_app_or in H as [H | H]; [ | apply in_app_or in H as [H | H] ].
  - apply in_map_iff in H as ([i' p'] & E & Hin). cbn in E.
    injection E as Hb Hi Hp. subst i' p'. right.
    split; [ symmetry; exact Hb | exact Hin ].
  - apply in_map_iff in H as ([i' r'] & E & _). discriminate E.
  - destruct H as [E | [E | []]]; discriminate E.
Qed.

Lemma known_witness_params_in (id : code_id) (ps rs : list node)
    (exn : node) (a : acc) (i : nat) (p : node) :
  (i, p) ∈ indexed ps ->
  Fact_parameter (Node_made (acc_next a)) i p
  ∈ acc_facts (snd (create_known_arity_call_witness id ps rs exn a)).
Proof.
  intros Hin. unfold create_known_arity_call_witness, fresh, add_facts.
  cbn [fst snd acc_facts acc_next].
  apply in_or_app. left. apply in_or_app. left. apply in_map_iff.
  exists (i, p). split; [ reflexivity | exact Hin ].
Qed.

Lemma note_simples_facts (l : list simple) (a : acc) :
  acc_facts (note_simples l a) = acc_facts a.
Proof.
  unfold note_simples. revert a.
  induction l as [ | s l IH]; intros a; [ reflexivity | ].
  cbn [List.fold_left]. rewrite IH. destruct s; reflexivity.
Qed.

Lemma known_widget_args (env : traverse_env) (ap : apply_expr)
    (rs : list node) (exn : node) (a : acc) (s : node) (i : nat)
    (b : node) :
  Fact_argument s i b
  ∈ acc_facts (snd (make_known_arity_apply_widget env ap rs exn a)) ->
  Fact_argument s i b ∈ acc_facts a
  ∨ (b = Node_made (acc_next a)
     ∧ ∃ x : simple, (i, x) ∈ indexed (ap_args ap) ∧ s = node_of_simple x).
Proof.
  unfold make_known_arity_apply_widget, fresh, cond_alias, add_fact,
    add_facts.
  cbn [fst snd acc_facts acc_next]. intros H0.
  destruct (env_current_code_id env); cbn [acc_facts] in H0;
    rewrite note_simples_facts in H0; cbn [acc_facts] in H0;
    rewrite !in_app_iff in H0;
    destruct H0 as [[E | []] | [[H0 | [H0 | H0]] | H0]];
    try discriminate E; try (left; exact H0);
    try (apply in_map_iff in H0 as ([i' r'] & E & _); discriminate E);
    try (destruct H0 as [E | [E | [E | []]]]; discriminate E).
  all: apply in_map_iff in H0 as ([i' x] & E & Hin); cbn in E;
    injection E as Hs Hi Hb; subst i'; right;
    split; [ symmetry; exact Hb
           | exists x; split; [ exact Hin | symmetry; exact Hs ] ].
Qed.

Lemma known_widget_args_in (env : traverse_env) (ap : apply_expr)
    (rs : list node) (exn : node) (a : acc) (i : nat) (x : simple) :
  (i, x) ∈ indexed (ap_args ap) ->
  Fact_argument (node_of_simple x) i (Node_made (acc_next a))
  ∈ acc_facts (snd (make_known_arity_apply_widget env ap rs exn a)).
Proof.
  intros Hin.
  unfold make_known_arity_apply_widget, fresh, cond_alias, add_fact,
    add_facts.
  cbn [fst snd acc_facts acc_next].
  destruct (env_current_code_id env); cbn [acc_facts];
    rewrite note_simples_facts; cbn [acc_facts]; rewrite !in_app_iff;
    right; left; left; apply in_map_iff;
    exists (i, x); (split; [ reflexivity | exact Hin ]).
Qed.

Theorem masked_witness_params : masked_witness_params_statement.
Proof.
  intros id mask ps1 ps rs1 rs exn1 exn a1 a rn pm w b i p Hlen Hmap Hw
    Hpm Hin.
  destruct (known_witness_params id ps1 rs1 exn1 (facts_cleared a1) b i p
              Hin)
    as [H | (Hb & Hip)]; [ destruct H | ].
  cbn [facts_cleared acc_next] in Hb. subst b.
  apply indexed_nth_iff in Hip.
  pose proof (map_nth_error rn i ps1 Hip) as Hip'. rewrite Hmap in Hip'.
  destruct (kept_positions_nth mask ps i (rn p) Hlen Hip')
    as (m & Hf & Hm).
  rewrite (moved_kept pm _ w mask i m Hpm Hf), Hw.
  apply known_witness_params_in. apply indexed_nth_iff. exact Hm.
Qed.

Theorem masked_widget_args : masked_widget_args_statement.
Proof.
  intros env mask ap1 ap rs1 rs exn1 exn a1 a rn pm w s i b Hlen Hargs
    Hvars Hw Hpm Hin.
  destruct (known_widget_args env ap1 rs1 exn1 (facts_cleared a1) s i b Hin)
    as [H | (Hb & x & Hix & Hs)]; [ destruct H | ].
  cbn [facts_cleared acc_next] in Hb. subst b s.
  apply indexed_nth_iff in Hix. rewrite Hargs in Hix.
  destruct (kept_positions_nth' mask (ap_args ap) i x Hlen Hix)
    as (m & Hf & Hm).
  rewrite (moved_kept pm _ w mask i m Hpm Hf), Hw.
  rewrite (Hvars x (nth_error_In _ _ Hm)).
  apply known_widget_args_in. apply indexed_nth_iff. exact Hm.
Qed.

Module X.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
End X.

Theorem interior_param_example : interior_param_example_statement.
Proof.
  unfold interior_param_example_statement. cbv zeta.
  assert (HL : least_solution (fun _ => false)
                 (traverse_unit Auto X.interface InteriorExample.unit_expr)
                 InteriorExample.tables)
    by (apply (FlambdaReaperLeastProofs.check_least_sound _ _ 100);
        vm_compute; reflexivity).
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact HL | ].
  split; [ vm_compute; reflexivity | ].
  refine (FlambdaReaperUnboxingRefinesWithin17Proofs
          .cc_positions_auto_ret_wk_refines_observably (fun _ => false)
            X.interface InteriorExample.unit_expr InteriorExample.tables [] []
            [] true (fun _ => false) InteriorExample.shift []
            _ _ _ _ _ _ _ _ _ _ _ _ _ HL _ _ _ _);
    [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
    | vm_compute; reflexivity .. ].
Qed.

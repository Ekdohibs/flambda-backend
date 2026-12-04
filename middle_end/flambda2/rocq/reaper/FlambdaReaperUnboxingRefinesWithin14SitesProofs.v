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

(* The proofs of FlambdaReaperUnboxingRefinesWithin14SitesSpec.v: the
   invariant of the traversal is
   FlambdaReaperUnboxingRefinesWithin14WitnessProofs.v; the other
   statements follow from those of
   FlambdaReaperUnboxingRefinesWithin13Proofs.v. The examples are
   computed. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperSolutionProofs FlambdaReaperRebuild
  FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec
  FlambdaReaperUnboxingRefinesWithin13Spec
  FlambdaReaperUnboxingRefinesWithin14SitesSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin13Proofs
  FlambdaReaperUnboxingRefinesWithin14WitnessProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W13P.
  Import FlambdaReaperUnboxingRefinesWithin13Proofs.
  Abbreviation unit_calls_ok_mono := unit_calls_ok_mono (only parsing).
  Abbreviation plain_analysis_within_read_masked :=
    plain_analysis_within_read_masked (only parsing).
  Abbreviation plain_masked_flow3_refines_cc :=
    plain_masked_flow3_refines_cc (only parsing).
  Abbreviation plain_masked_flow3_observably_local :=
    plain_masked_flow3_observably_local (only parsing).
  Abbreviation plain_masked_flow3_refines_observably :=
    plain_masked_flow3_refines_observably (only parsing).
  Abbreviation plain_masked_never_refines_cc :=
    plain_masked_never_refines_cc (only parsing).
  Abbreviation plain_masked_never_observably_local :=
    plain_masked_never_observably_local (only parsing).
  Abbreviation plain_masked_never_refines_observably :=
    plain_masked_never_refines_observably (only parsing).
  Abbreviation plain_read_nonvalue_masked :=
    plain_read_nonvalue_masked (only parsing).
  Abbreviation plain_read_kinded_masked :=
    plain_read_kinded_masked (only parsing).
End W13P.
Module W14W.
  Import FlambdaReaperUnboxingRefinesWithin14WitnessProofs.
  Abbreviation witness_of_traversal := witness_of_traversal (only parsing).
End W14W.

(* ======================================================================== *)
(* The sites of an argument                                                 *)
(* ======================================================================== *)

Lemma aliased_spec (F : facts) (w a : node) :
  aliased_from_widget F w a = true ->
  (w, a) ∈ f_alias F ∨ ∃ c, (c, w, a) ∈ f_propagate F.
Proof.
  unfold aliased_from_widget. intros H. apply orb_true_iff in H as [H | H].
  - left. apply mem_pair_In. exact H.
  - right. apply existsb_exists in H.
    destruct H as [[[c to_] from] [Hin H]].
    apply andb_true_iff in H as [H1 H2].
    apply node_eqb_eq in H1, H2. subst. exists c. exact Hin.
Qed.

Theorem witness_of_traversal : witness_of_traversal_statement.
Proof.
  intros u e f i w a n Harg Hacc Hal.
  exact (W14W.witness_of_traversal u e f i w a n Harg Hacc
           (aliased_spec _ _ _ Hal)).
Qed.

Theorem site_known_dropped : site_known_dropped_statement.
Proof.
  intros u e T f i w Harg H. unfold site_known in H. unfold site_dropped.
  apply existsb_exists in H. destruct H as [[[a fl] n] [Hin H]].
  apply andb_true_iff in H as [H Hm]. apply andb_true_iff in H as [Hf Hal].
  apply field_eqb_eq in Hf. subst fl.
  destruct (witness_of_traversal u e f i w a n Harg Hin Hal) as [Ho Hc].
  rewrite Hc, andb_true_r. apply existsb_exists.
  exists (a, Field_call_witness Known_arity_code_pointer, n).
  split; [ exact Hin | ].
  rewrite field_eqb_refl, Ho, Hm. reflexivity.
Qed.

Theorem site_known_unused_dropped : site_known_unused_dropped_statement.
Proof.
  intros u e T f i w Harg H. unfold site_known_unused in H.
  unfold site_dropped_unused.
  apply existsb_exists in H. destruct H as [[[a fl] n] [Hin H]].
  apply andb_true_iff in H as [H Hp]. apply andb_true_iff in H as [H Hm].
  apply andb_true_iff in H as [Hf Hal].
  apply field_eqb_eq in Hf. subst fl.
  destruct (witness_of_traversal u e f i w a n Harg Hin Hal) as [Ho Hc].
  rewrite Hc, andb_true_r. apply existsb_exists.
  exists (a, Field_call_witness Known_arity_code_pointer, n).
  split; [ exact Hin | ].
  rewrite field_eqb_refl, Ho, Hm, Hp. reflexivity.
Qed.

Lemma known_sites_dropped (u : unit_interface) (e : expr) (T : tables)
    (n : node) :
  known_sites_ok (traverse_unit Auto u e) T n = true ->
  dropped_sites_ok (traverse_unit Auto u e) T n = true.
Proof.
  unfold known_sites_ok, dropped_sites_ok. rewrite !forallb_forall.
  intros H [[f i] w] Hin. specialize (H _ Hin). cbv beta iota in H |- *.
  destruct (node_eqb f n); cbn [negb orb] in H |- *; [ | reflexivity ].
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left | right; exact H ].
  exact (site_known_dropped u e T f i w Hin H).
Qed.

Lemma known_sites_unused_dropped (u : unit_interface) (e : expr)
    (T : tables) (n : node) :
  known_sites_unused (traverse_unit Auto u e) T n = true ->
  dropped_sites_unused (traverse_unit Auto u e) T n = true.
Proof.
  unfold known_sites_unused, dropped_sites_unused. rewrite !forallb_forall.
  intros H [[f i] w] Hin. specialize (H _ Hin). cbv beta iota in H |- *.
  destruct (node_eqb f n); cbn [negb orb] in H |- *; [ | reflexivity ].
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left | right; exact H ].
  exact (site_known_unused_dropped u e T f i w Hin H).
Qed.

Theorem dropped_known_masked : dropped_known_masked_statement.
Proof.
  intros u e T ap H. unfold dropped_known in H. unfold dropped_masked.
  destruct (ap_callee ap); try reflexivity;
    rewrite forallb_forall in H |- *; intros [keep s0] Hin;
    specialize (H _ Hin); cbv beta iota in H |- *;
    (destruct keep; [ reflexivity | ]); cbn [orb] in H |- *;
    (destruct s0; try reflexivity);
    apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    solve [ left; exact H
          | right; exact (known_sites_dropped u e T _ H) ].
Qed.

Theorem dropped_unused_known_masked :
  dropped_unused_known_masked_statement.
Proof.
  intros u e T ap H. unfold dropped_unused_known in H.
  unfold dropped_unused_masked.
  destruct (ap_callee ap); try reflexivity;
    rewrite forallb_forall in H |- *; intros [keep s0] Hin;
    specialize (H _ Hin); cbv beta iota in H |- *;
    (destruct keep; [ reflexivity | ]); cbn [orb] in H |- *;
    (destruct s0; try reflexivity);
    apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    solve [ left; exact H
          | right; exact (known_sites_unused_dropped u e T _ H) ].
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Lemma known_masked_calls (u : unit_interface) (e : expr) (T : tables) :
  unit_calls_ok (dropped_known (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_masked (traverse_unit Auto u e) T) e = true.
Proof.
  apply W13P.unit_calls_ok_mono. intros ap. apply dropped_known_masked.
Qed.

Lemma known_unused_calls (u : unit_interface) (e : expr) (T : tables) :
  unit_calls_ok (dropped_unused_known (traverse_unit Auto u e) T) e = true ->
  unit_calls_ok (dropped_unused_masked (traverse_unit Auto u e) T) e
  = true.
Proof.
  apply W13P.unit_calls_ok_mono. intros ap.
  apply dropped_unused_known_masked.
Qed.

Ltac known_tac thm :=
  red; intros;
  match goal with
  | Hm : unit_calls_ok (dropped_known (traverse_unit Auto ?u ?e) ?T) _
         = true |- _ =>
    pose proof (known_masked_calls u e T Hm)
  | Hm : unit_calls_ok (dropped_unused_known (traverse_unit Auto ?u ?e) ?T) _
         = true |- _ =>
    pose proof (known_unused_calls u e T Hm)
  end;
  eapply thm; eassumption.

Theorem plain_analysis_within_read_known :
  plain_analysis_within_read_known_statement.
Proof. known_tac W13P.plain_analysis_within_read_masked. Qed.

Theorem plain_known_flow3_refines_cc :
  plain_known_flow3_refines_cc_statement.
Proof. known_tac W13P.plain_masked_flow3_refines_cc. Qed.

Theorem plain_known_flow3_observably_local :
  plain_known_flow3_observably_local_statement.
Proof. known_tac W13P.plain_masked_flow3_observably_local. Qed.

Theorem plain_known_flow3_refines_observably :
  plain_known_flow3_refines_observably_statement.
Proof. known_tac W13P.plain_masked_flow3_refines_observably. Qed.

Theorem plain_known_never_refines_cc :
  plain_known_never_refines_cc_statement.
Proof. known_tac W13P.plain_masked_never_refines_cc. Qed.

Theorem plain_known_never_observably_local :
  plain_known_never_observably_local_statement.
Proof. known_tac W13P.plain_masked_never_observably_local. Qed.

Theorem plain_known_never_refines_observably :
  plain_known_never_refines_observably_statement.
Proof. known_tac W13P.plain_masked_never_refines_observably. Qed.

Theorem plain_read_nonvalue_known : plain_read_nonvalue_known_statement.
Proof. known_tac W13P.plain_read_nonvalue_masked. Qed.

Theorem plain_read_kinded_known : plain_read_kinded_known_statement.
Proof. known_tac W13P.plain_read_kinded_masked. Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

Theorem known_examples : known_examples_statement.
Proof.
  unfold known_examples_statement.
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.

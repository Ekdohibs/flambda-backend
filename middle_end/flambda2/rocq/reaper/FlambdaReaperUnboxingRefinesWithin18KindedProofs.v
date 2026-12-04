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

(* The proofs of FlambdaReaperUnboxingRefinesWithin18KindedSpec.v.
   Nothing here needs review: the lemmas are in
   FlambdaReaperUnboxingRefinesWithin18NonvalueProofs.v, and the
   statements of the class follow from those of
   FlambdaReaperUnboxingRefinesWithin9Proofs.v as in
   FlambdaReaperUnboxingRefinesWithin12Proofs.v, the tables of the
   schedule being closed. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaWellKindedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12KindsSpec FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin18KindedSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin18NonvalueProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W9P.
  Import FlambdaReaperUnboxingRefinesWithin9Proofs.
  Abbreviation read_flow3_refines_cc := read_flow3_refines_cc (only parsing).
  Abbreviation read_flow3_observably_local :=
    read_flow3_observably_local (only parsing).
  Abbreviation read_flow3_refines_observably :=
    read_flow3_refines_observably (only parsing).
  Abbreviation read_never_refines_cc := read_never_refines_cc (only parsing).
  Abbreviation read_never_observably_local :=
    read_never_observably_local (only parsing).
  Abbreviation read_never_refines_observably :=
    read_never_refines_observably (only parsing).
End W9P.
Module W18N.
  Import FlambdaReaperUnboxingRefinesWithin18NonvalueProofs.
  Abbreviation sched_plain_read_nonvalue_gen :=
    sched_plain_read_nonvalue_gen (only parsing).
  Abbreviation sched_plain_returns_unused_nonvalue_gen :=
    sched_plain_returns_unused_nonvalue_gen (only parsing).
  Abbreviation sched_nonvalue_unused_of_isolated_gen :=
    sched_nonvalue_unused_of_isolated_gen (only parsing).
  Abbreviation sched_plain_kinded_nonvalue_gen :=
    sched_plain_kinded_nonvalue_gen (only parsing).
End W18N.

(* ======================================================================== *)
(* The analysis of the first rebuilt unit                                   *)
(* ======================================================================== *)

Theorem sched_plain_read_nonvalue : sched_plain_read_nonvalue_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HS Hvu Hret.
  exact (W18N.sched_plain_read_nonvalue_gen flag u e T cannot_change pdc Hpu
           Hcc Hpr Hco HS Hvu Hret).
Qed.

Theorem sched_plain_returns_unused_nonvalue :
  sched_plain_returns_unused_nonvalue_statement.
Proof.
  intros flag u e T pdc Hpu Hpr HS Hvu.
  exact (W18N.sched_plain_returns_unused_nonvalue_gen flag u e T pdc Hpu Hpr
           HS Hvu).
Qed.

Theorem sched_nonvalue_unused_of_isolated :
  sched_nonvalue_unused_of_isolated_statement.
Proof.
  intros F T e HS Hiso.
  exact (W18N.sched_nonvalue_unused_of_isolated_gen F T e HS Hiso).
Qed.

Theorem sched_plain_kinded_nonvalue : sched_plain_kinded_nonvalue_statement.
Proof.
  intros flag u e T Hpu HS Hk.
  exact (W18N.sched_plain_kinded_nonvalue_gen flag u e T Hpu HS Hk).
Qed.

Theorem sched_plain_returns_unused_kinded :
  sched_plain_returns_unused_kinded_statement.
Proof.
  intros flag u e T pdc Hpu Hpr HS Hk.
  exact (W18N.sched_plain_returns_unused_nonvalue_gen flag u e T pdc Hpu Hpr
           HS (W18N.sched_plain_kinded_nonvalue_gen flag u e T Hpu HS Hk)).
Qed.

Theorem sched_plain_read_kinded_least :
  sched_plain_read_kinded_least_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hkept HS Hk.
  pose proof (W18N.sched_plain_kinded_nonvalue_gen flag u e T Hpu HS Hk)
    as Hnv.
  exact (W18N.sched_plain_read_nonvalue_gen flag u e T cannot_change pdc Hpu
           Hcc Hpr Hkept HS Hnv
           (W18N.sched_plain_returns_unused_nonvalue_gen flag u e T pdc Hpu
              Hpr HS Hnv)).
Qed.

(* ======================================================================== *)
(* The statements of the class                                              *)
(* ======================================================================== *)

Ltac finish_s :=
  first
    [ assumption
    | exact W5P.no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : schedule_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj2 H)
      end ].

(* The analysis of the first rebuilt unit within the unit's, with
   [nonvalue_unused_ok] and [returns_unused_ok] derived. *)
Ltac sched_kinded flag u e T cannot_change pdc :=
  let Hnv := fresh "Hnv" in
  let Hret := fresh "Hret" in
  assert (Hnv : nonvalue_unused_ok T e = true)
    by (apply (W18N.sched_plain_kinded_nonvalue_gen flag u e T);
        assumption);
  assert (Hret : returns_unused_ok (traverse_unit flag u e) T = true)
    by (apply (W18N.sched_plain_returns_unused_nonvalue_gen flag u e T pdc);
        assumption);
  destruct (W18N.sched_plain_read_nonvalue_gen flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.

Theorem sched_kinded_flow3_refines_cc :
  sched_kinded_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_kinded flag u e T cannot_change pdc.
  apply (W9P.read_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_kinded_flow3_observably_local :
  sched_kinded_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_kinded flag u e T cannot_change pdc.
  apply (W9P.read_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_kinded_flow3_refines_observably :
  sched_kinded_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_kinded flag u e T cannot_change pdc.
  apply (W9P.read_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_kinded_never_refines_cc :
  sched_kinded_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_kinded flag u e T cannot_change pdc.
  apply (W9P.read_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_kinded_never_observably_local :
  sched_kinded_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_kinded flag u e T cannot_change pdc.
  apply (W9P.read_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_kinded_never_refines_observably :
  sched_kinded_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_kinded flag u e T cannot_change pdc.
  apply (W9P.read_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

(* ======================================================================== *)
(* The class with [nonvalue_unused_ok]                                      *)
(* ======================================================================== *)

Theorem sched_plain_read_nonvalue_least :
  sched_plain_read_nonvalue_least_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hkept HS Hnv.
  exact (W18N.sched_plain_read_nonvalue_gen flag u e T cannot_change pdc Hpu
           Hcc Hpr Hkept HS Hnv
           (W18N.sched_plain_returns_unused_nonvalue_gen flag u e T pdc Hpu
              Hpr HS Hnv)).
Qed.

(* The analysis of the first rebuilt unit within the unit's, with
   [returns_unused_ok] derived from [nonvalue_unused_ok]. *)
Ltac sched_nonvalue flag u e T cannot_change pdc :=
  let Hret := fresh "Hret" in
  assert (Hret : returns_unused_ok (traverse_unit flag u e) T = true)
    by (apply (W18N.sched_plain_returns_unused_nonvalue_gen flag u e T pdc);
        assumption);
  destruct (W18N.sched_plain_read_nonvalue_gen flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.

Theorem sched_nonvalue_flow3_refines_cc :
  sched_nonvalue_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_nonvalue flag u e T cannot_change pdc.
  apply (W9P.read_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_nonvalue_flow3_observably_local :
  sched_nonvalue_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_nonvalue flag u e T cannot_change pdc.
  apply (W9P.read_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_nonvalue_flow3_refines_observably :
  sched_nonvalue_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  sched_nonvalue flag u e T cannot_change pdc.
  apply (W9P.read_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_nonvalue_never_refines_cc :
  sched_nonvalue_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_nonvalue flag u e T cannot_change pdc.
  apply (W9P.read_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_nonvalue_never_observably_local :
  sched_nonvalue_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_nonvalue flag u e T cannot_change pdc.
  apply (W9P.read_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_nonvalue_never_refines_observably :
  sched_nonvalue_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  sched_nonvalue flag u e T cannot_change pdc.
  apply (W9P.read_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

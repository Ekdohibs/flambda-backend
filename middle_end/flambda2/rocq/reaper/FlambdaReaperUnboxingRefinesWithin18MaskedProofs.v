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

(* The proofs of FlambdaReaperUnboxingRefinesWithin18MaskedSpec.v. Nothing
   here needs review: the lemmas are in
   FlambdaReaperUnboxingRefinesWithin18PoisonedProofs.v and
   FlambdaReaperUnboxingRefinesWithin18MaskProofs.v, and the statements of
   the class follow from those of
   FlambdaReaperUnboxingRefinesWithin9Proofs.v as in
   FlambdaReaperUnboxingRefinesWithin12ArgsProofs.v and
   FlambdaReaperUnboxingRefinesWithin13Proofs.v, the tables of the schedule
   being closed. *)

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
  FlambdaReaperUnboxingRefinesWithin12KindsSpec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec
  FlambdaReaperUnboxingRefinesWithin13Spec
  FlambdaReaperUnboxingRefinesWithin14SitesSpec FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin18MaskedSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin18DroppedProofs
  FlambdaReaperUnboxingRefinesWithin18NonvalueProofs
  FlambdaReaperUnboxingRefinesWithin18PoisonedProofs
  FlambdaReaperUnboxingRefinesWithin18MaskProofs
  FlambdaReaperUnboxingRefinesWithin14SitesProofs.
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
Module W18D.
  Import FlambdaReaperUnboxingRefinesWithin18DroppedProofs.
  Abbreviation sched_plain_read_usages_dropped_gen :=
    sched_plain_read_usages_dropped_gen (only parsing).
  Abbreviation sched_plain_analysis_within_read_dropped_gen :=
    sched_plain_analysis_within_read_dropped_gen (only parsing).
End W18D.
Module W18Po.
  Import FlambdaReaperUnboxingRefinesWithin18PoisonedProofs.
  Abbreviation sched_plain_analysis_within_read_poisoned_gen :=
    sched_plain_analysis_within_read_poisoned_gen (only parsing).
  Abbreviation sched_plain_read_nonvalue_poisoned_gen :=
    sched_plain_read_nonvalue_poisoned_gen (only parsing).
End W18Po.
Module W18M.
  Import FlambdaReaperUnboxingRefinesWithin18MaskProofs.
  Abbreviation sched_masked_reached := sched_masked_reached (only parsing).
  Abbreviation sched_masked_unused_reached :=
    sched_masked_unused_reached (only parsing).
End W18M.
Module W14S.
  Import FlambdaReaperUnboxingRefinesWithin14SitesProofs.
  Abbreviation known_masked_calls := known_masked_calls (only parsing).
  Abbreviation known_unused_calls := known_unused_calls (only parsing).
End W14S.
Module W18N.
  Import FlambdaReaperUnboxingRefinesWithin18NonvalueProofs.
  Abbreviation sched_plain_returns_unused_nonvalue_gen :=
    sched_plain_returns_unused_nonvalue_gen (only parsing).
  Abbreviation sched_plain_kinded_nonvalue_gen :=
    sched_plain_kinded_nonvalue_gen (only parsing).
End W18N.

Ltac finish_s :=
  first
    [ assumption
    | exact W5P.no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : schedule_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj2 H)
      end ].

(* ======================================================================== *)
(* The arguments that the mask drops                                        *)
(* ======================================================================== *)

Theorem sched_plain_read_usages_dropped :
  sched_plain_read_usages_dropped_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr HS.
  exact (W18D.sched_plain_read_usages_dropped_gen flag u e T cannot_change
           pdc Hpu Hcc Hpr Hdr HS).
Qed.

Theorem sched_plain_analysis_within_read_dropped :
  sched_plain_analysis_within_read_dropped_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr HS Hcu.
  exact (W18D.sched_plain_analysis_within_read_dropped_gen flag u e T
           cannot_change pdc Hpu Hcc Hpr Hdr HS Hcu).
Qed.

Theorem sched_dropped_flow3_refines_cc :
  sched_dropped_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (W18D.sched_plain_analysis_within_read_dropped_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_dropped_flow3_observably_local :
  sched_dropped_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (W18D.sched_plain_analysis_within_read_dropped_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_dropped_flow3_refines_observably :
  sched_dropped_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (W18D.sched_plain_analysis_within_read_dropped_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_dropped_never_refines_cc :
  sched_dropped_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (W18D.sched_plain_analysis_within_read_dropped_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_dropped_never_observably_local :
  sched_dropped_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (W18D.sched_plain_analysis_within_read_dropped_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_dropped_never_refines_observably :
  sched_dropped_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (W18D.sched_plain_analysis_within_read_dropped_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

(* ======================================================================== *)
(* Arguments given poison                                                   *)
(* ======================================================================== *)

Theorem sched_plain_analysis_within_read_poisoned :
  sched_plain_analysis_within_read_poisoned_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr HS Hcu.
  exact (W18Po.sched_plain_analysis_within_read_poisoned_gen flag u e T
           cannot_change pdc Hpu Hcc Hpr Hdr HS Hcu).
Qed.

Theorem sched_poisoned_flow3_refines_cc :
  sched_poisoned_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (W18Po.sched_plain_analysis_within_read_poisoned_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_poisoned_flow3_observably_local :
  sched_poisoned_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (W18Po.sched_plain_analysis_within_read_poisoned_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_poisoned_flow3_refines_observably :
  sched_poisoned_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (W18Po.sched_plain_analysis_within_read_poisoned_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_s.
Qed.

Theorem sched_poisoned_never_refines_cc :
  sched_poisoned_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (W18Po.sched_plain_analysis_within_read_poisoned_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_poisoned_never_observably_local :
  sched_poisoned_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (W18Po.sched_plain_analysis_within_read_poisoned_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_poisoned_never_refines_observably :
  sched_poisoned_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (W18Po.sched_plain_analysis_within_read_poisoned_gen flag u e T
              cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W9P.read_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_s.
Qed.

Theorem sched_plain_read_nonvalue_poisoned :
  sched_plain_read_nonvalue_poisoned_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr Hcnc HS Hvu Hret Hnu.
  exact (W18Po.sched_plain_read_nonvalue_poisoned_gen flag u e T
           cannot_change pdc Hpu Hcc Hpr Hdr Hcnc HS Hvu Hret Hnu).
Qed.

Theorem sched_plain_read_kinded_poisoned :
  sched_plain_read_kinded_poisoned_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hdr Hcnc HS Hk Hnu.
  pose proof (W18N.sched_plain_kinded_nonvalue_gen flag u e T Hpu HS Hk)
    as Hvu.
  exact (W18Po.sched_plain_read_nonvalue_poisoned_gen flag u e T
           cannot_change pdc Hpu Hcc Hpr Hdr Hcnc HS Hvu
           (W18N.sched_plain_returns_unused_nonvalue_gen flag u e T pdc Hpu
              Hpr HS Hvu)
           Hnu).
Qed.

(* ======================================================================== *)
(* The masks of the calls                                                   *)
(* ======================================================================== *)

Ltac sched_masked_unused_tac thm :=
  red; intros;
  match goal with
  | HL : schedule_solution _ (traverse_unit Auto ?u ?e) ?T,
    Hm : unit_calls_ok (dropped_unused_masked _ _) _ = true |- _ =>
    pose proof (W18M.sched_masked_unused_reached u e T HL Hm)
  end;
  eapply thm; eassumption.

Ltac sched_masked_tac thm :=
  red; intros;
  match goal with
  | HL : schedule_solution _ (traverse_unit Auto ?u ?e) ?T,
    Hm : unit_calls_ok (dropped_masked _ _) _ = true |- _ =>
    pose proof (W18M.sched_masked_reached u e T HL Hm)
  end;
  eapply thm; eassumption.

Theorem sched_plain_analysis_within_read_masked :
  sched_plain_analysis_within_read_masked_statement.
Proof. sched_masked_tac sched_plain_analysis_within_read_poisoned. Qed.

Theorem sched_masked_flow3_refines_cc :
  sched_masked_flow3_refines_cc_statement.
Proof. sched_masked_tac sched_poisoned_flow3_refines_cc. Qed.

Theorem sched_masked_flow3_observably_local :
  sched_masked_flow3_observably_local_statement.
Proof. sched_masked_tac sched_poisoned_flow3_observably_local. Qed.

Theorem sched_masked_flow3_refines_observably :
  sched_masked_flow3_refines_observably_statement.
Proof. sched_masked_tac sched_poisoned_flow3_refines_observably. Qed.

Theorem sched_masked_never_refines_cc :
  sched_masked_never_refines_cc_statement.
Proof. sched_masked_tac sched_poisoned_never_refines_cc. Qed.

Theorem sched_masked_never_observably_local :
  sched_masked_never_observably_local_statement.
Proof. sched_masked_tac sched_poisoned_never_observably_local. Qed.

Theorem sched_masked_never_refines_observably :
  sched_masked_never_refines_observably_statement.
Proof. sched_masked_tac sched_poisoned_never_refines_observably. Qed.

Theorem sched_plain_read_nonvalue_masked :
  sched_plain_read_nonvalue_masked_statement.
Proof. sched_masked_unused_tac sched_plain_read_nonvalue_poisoned. Qed.

Theorem sched_plain_read_kinded_masked :
  sched_plain_read_kinded_masked_statement.
Proof. sched_masked_unused_tac sched_plain_read_kinded_poisoned. Qed.

(* ======================================================================== *)
(* The sites derived from the traversal                                     *)
(* ======================================================================== *)

Ltac sched_known_tac thm :=
  red; intros;
  match goal with
  | Hm : unit_calls_ok (dropped_known (traverse_unit Auto ?u ?e) ?T) _
         = true |- _ =>
    pose proof (W14S.known_masked_calls u e T Hm)
  | Hm : unit_calls_ok (dropped_unused_known (traverse_unit Auto ?u ?e) ?T) _
         = true |- _ =>
    pose proof (W14S.known_unused_calls u e T Hm)
  end;
  eapply thm; eassumption.

Theorem sched_plain_analysis_within_read_known :
  sched_plain_analysis_within_read_known_statement.
Proof. sched_known_tac sched_plain_analysis_within_read_masked. Qed.

Theorem sched_known_flow3_refines_cc :
  sched_known_flow3_refines_cc_statement.
Proof. sched_known_tac sched_masked_flow3_refines_cc. Qed.

Theorem sched_known_flow3_observably_local :
  sched_known_flow3_observably_local_statement.
Proof. sched_known_tac sched_masked_flow3_observably_local. Qed.

Theorem sched_known_flow3_refines_observably :
  sched_known_flow3_refines_observably_statement.
Proof. sched_known_tac sched_masked_flow3_refines_observably. Qed.

Theorem sched_known_never_refines_cc :
  sched_known_never_refines_cc_statement.
Proof. sched_known_tac sched_masked_never_refines_cc. Qed.

Theorem sched_known_never_observably_local :
  sched_known_never_observably_local_statement.
Proof. sched_known_tac sched_masked_never_observably_local. Qed.

Theorem sched_known_never_refines_observably :
  sched_known_never_refines_observably_statement.
Proof. sched_known_tac sched_masked_never_refines_observably. Qed.

Theorem sched_plain_read_nonvalue_known :
  sched_plain_read_nonvalue_known_statement.
Proof. sched_known_tac sched_plain_read_nonvalue_masked. Qed.

Theorem sched_plain_read_kinded_known :
  sched_plain_read_kinded_known_statement.
Proof. sched_known_tac sched_plain_read_kinded_masked. Qed.

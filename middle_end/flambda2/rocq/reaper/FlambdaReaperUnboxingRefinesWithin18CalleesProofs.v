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

(* [plain_callees_used_statement] of
   FlambdaReaperUnboxingRefinesWithin7Spec.v for the tables of the
   compiler's schedule. Nothing here needs review.

   The proof of FlambdaReaperUnboxingRefinesWithin7Proofs.v reads two
   things of least tables: that they are closed, and that a code id with a
   use has any usage (FlambdaReaperWrapperShapeProofs.traverse_used_code_ids),
   which the tables of the schedule have
   (FlambdaReaperUnboxingRefinesClosuresScheduleProofs.schedule_used_code_ids).
   The proof is that of FlambdaReaperUnboxingRefinesWithin7Proofs.v with
   these. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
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
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Proofs
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesUnitFlowProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs FlambdaReaperCallingConventionsSpec
  FlambdaReaperCallingConventionsProofs FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs FlambdaReaperWrapperShapeProofs
  FlambdaReaperUnboxingRefinesWithin7CalleeProofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin7SimProofs
  FlambdaReaperUnboxingRefinesWithin7PoisonProofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs FlambdaReaperScheduleSpec.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W7C.
  Import FlambdaReaperUnboxingRefinesWithin7CalleeProofs.
  Abbreviation not_made := not_made (only parsing).
  Abbreviation known := known (only parsing).
  Abbreviation rebuilt_callees := rebuilt_callees (only parsing).
End W7C.
Module W7P.
  Import FlambdaReaperUnboxingRefinesWithin7Proofs.
  Abbreviation callee_used := callee_used (only parsing).
End W7P.

(* ======================================================================== *)
(* The callees of the direct calls                                          *)
(* ======================================================================== *)

Theorem sched_plain_callees_used (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  callees_used T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
  = true.
Proof.
  intros Hpu Hcc Hpr HL.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  destruct (plain_unit_facts flag (fun _ => false) u e T cannot_change pdc
              True (fun _ => true)
              (fun en ap _ => rebuild_arguments_le _ _ en ap)
              (unit_calls_ok_true e) Hpu Hcc Hpr (proj2 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound _ _ T
                (proj2 HL)) as HS.
  pose proof (facts_within_eq (fun _ => false) T _ L1 L r True HF HS Hok)
    as Hw.
  pose proof (FlambdaReaperUnboxingRefinesClosuresScheduleProofs
                .schedule_used_code_ids flag
                (fun _ => false) u e T W5P.no_local_slots HL) as Hcu.
  rewrite <- HF1 in Hw.
  unfold callees_used. apply forallb_forall. intros [[c t] f] Hin.
  pose proof Hin as Hin'. rewrite E1 in Hin'.
  destruct (W7C.rebuilt_callees flag u e (traverse_unit flag u e)
              (solution_of_tables T) pdc Hpu c t f Hin')
    as [Hm (aw & w & called & H1 & H2 & H3 & H4)].
  rewrite <- E1 in H1, H2, H3, H4.
  pose proof (W7P.callee_used (traverse_unit flag u e) T _ r HS Hcu Hk Hw
                c aw w called Hm H1 H2 H3 H4) as Hu.
  cbv beta iota.
  destruct c; try (exfalso; exact (Hm _ eq_refl)); exact Hu.
Qed.

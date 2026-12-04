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
(* [plain_analysis_within_read_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v for the tables of the
   compiler's schedule. Nothing here needs review: the proof of
   FlambdaReaperUnboxingRefinesWithin12ArgsProofs.v
   ([plain_analysis_within_read_poisoned_g]) reads of the tables that they
   are closed, [plain_unit_reads_rest], [plain_callees_used] and the fields
   given poison of [constructor_sites_from_g] ([tables_ok]), which hold of
   the tables of the schedule
   (FlambdaReaperUnboxingRefinesWithin18ReadsProofs.v,
   FlambdaReaperUnboxingRefinesWithin18CalleesProofs.v,
   FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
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
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin10Proofs
  FlambdaReaperUnboxingRefinesWithin12ShapeProofs
  FlambdaReaperUnboxingRefinesWithin12Proofs
  FlambdaReaperWrapperShapeProofs
  FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesWithin12ArgsProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs
  FlambdaReaperUnboxingRefinesWithin18CalleesProofs
  FlambdaReaperUnboxingRefinesWithin18ReadsProofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs
  FlambdaReaperUnboxingRefinesWithin18NonvalueProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.

Module W18.
  Import FlambdaReaperUnboxingRefinesWithin18CalleesProofs.
  Abbreviation sched_plain_callees_used :=
    sched_plain_callees_used (only parsing).
End W18.
Module W18R.
  Import FlambdaReaperUnboxingRefinesWithin18ReadsProofs.
  Abbreviation sched_plain_unit_reads_rest :=
    sched_plain_unit_reads_rest (only parsing).
End W18R.
Module W18V.
  Import FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
  Abbreviation sched_tables_ok := sched_tables_ok (only parsing).
End W18V.
Module W12AP.
  Import FlambdaReaperUnboxingRefinesWithin12ArgsProofs.
  Abbreviation plain_analysis_within_read_poisoned_g :=
    plain_analysis_within_read_poisoned_g (only parsing).
  Abbreviation plain_read_nonvalue_poisoned_g :=
    plain_read_nonvalue_poisoned_g (only parsing).
End W12AP.

Local Abbreviation consts := Node_all_constants.

(* [plain_analysis_within_read_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v for the tables of the
   schedule. *)
Theorem sched_plain_analysis_within_read_poisoned_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (dropped_reached (traverse_unit flag u e) T) e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  s_any_usage (solution_of_tables T) Node_all_constants = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hdr HL.
  exact (W12AP.plain_analysis_within_read_poisoned_g flag u e T cannot_change
           pdc Hpu Hcc Hpr Hdr (W18V.sched_tables_ok _ _ HL)
           (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu Hcc
              Hpr HL)).
Qed.


(* [plain_read_nonvalue_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v for the tables of the
   schedule. *)
Theorem sched_plain_read_nonvalue_poisoned_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (dropped_unused_reached (traverse_unit flag u e) T) e
  = true ->
  unit_calls_ok callee_not_constant
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  nonvalue_unused_ok T e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true ->
  unused_args_no_usages (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hdr Hcnc HL.
  exact (W12AP.plain_read_nonvalue_poisoned_g flag u e T cannot_change pdc
           Hpu Hcc Hpr Hdr Hcnc (W18V.sched_tables_ok _ _ HL)
           (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu Hcc
              Hpr HL)
           (FlambdaReaperUnboxingRefinesClosuresScheduleProofs
              .schedule_used_code_ids flag (fun _ => false) u e T
              W5P.no_local_slots HL)).
Qed.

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
(* [plain_read_usages_dropped_statement] and
   [plain_analysis_within_read_dropped_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v for the tables of the
   compiler's schedule. Nothing here needs review: the proofs of
   FlambdaReaperUnboxingRefinesWithin10Proofs.v
   ([plain_read_usages_dropped_g], [plain_analysis_within_read_dropped_g])
   given the lemmas of FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v,
   FlambdaReaperUnboxingRefinesWithin18ReadsProofs.v and
   FlambdaReaperUnboxingRefinesWithin18CalleesProofs.v. *)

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
  FlambdaReaperUnboxingRefinesWithin10Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin8Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin10ShapeProofs
  FlambdaReaperWrapperShapeProofs FlambdaReaperScheduleProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs
  FlambdaReaperUnboxingRefinesWithin18CalleesProofs
  FlambdaReaperUnboxingRefinesWithin18ReadsProofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs
  FlambdaReaperUnboxingRefinesWithin10Proofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10RebuiltProofs
  FlambdaReaperScheduleSpec.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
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
Module W10P.
  Import FlambdaReaperUnboxingRefinesWithin10Proofs.
  Abbreviation plain_read_usages_dropped_g :=
    plain_read_usages_dropped_g (only parsing).
  Abbreviation plain_analysis_within_read_dropped_g :=
    plain_analysis_within_read_dropped_g (only parsing).
End W10P.

(* [plain_read_usages_dropped_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v for the tables of the
   schedule. *)
Theorem sched_plain_read_usages_dropped_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok
    (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = read_usages_ok (fun _ => false) (traverse_unit flag u e) T
          (rename_facts r
             (traverse_unit flag u
                (first_rebuild flag u e T cannot_change pdc))).
Proof.
  intros Hpu Hcc Hpr Hdr HL.
  exact (W10P.plain_read_usages_dropped_g flag u e T cannot_change pdc Hpu
           Hcc Hpr Hdr (W18V.sched_tables_ok _ _ HL)
           (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu
              Hcc Hpr HL)).
Qed.

(* [plain_analysis_within_read_dropped_statement] for the tables of the
   schedule. *)
Theorem sched_plain_analysis_within_read_dropped_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok
    (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
  = true ->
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
  exact (W10P.plain_analysis_within_read_dropped_g flag u e T cannot_change
           pdc Hpu Hcc Hpr Hdr (W18V.sched_tables_ok _ _ HL)
           (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
           (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu
              Hcc Hpr HL)).
Qed.

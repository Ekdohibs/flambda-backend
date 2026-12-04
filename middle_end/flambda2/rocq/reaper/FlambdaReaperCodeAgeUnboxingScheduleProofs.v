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

(* Proofs of the statements of FlambdaReaperCodeAgeUnboxingScheduleSpec.v:
   those of FlambdaReaperCodeAgeUnboxingProofs.v, with the statements of
   the reaper with types for the tables of the schedule. Nothing here
   needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaReaperRebuildSpec FlambdaCodeAgeCallsSpec FlambdaReaperCodeAgeSpec
  FlambdaReaperCodeAgeProofs FlambdaReaperCodeAgeUnboxingScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperCodeAgeUnboxingProofs
  FlambdaReaperTypesScheduleRebuildProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleTypesProofs.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaCodeAgeRelation.
Import ListNotations.

Module CAU.
  Import FlambdaReaperCodeAgeUnboxingProofs.
  Abbreviation refines_up_to_heap_aged_of_defined :=
    refines_up_to_heap_aged_of_defined (only parsing).
End CAU.

(* Abbreviations of the names this file uses from other modules. *)
Module TSR.
  Import FlambdaReaperTypesScheduleRebuildProofs.
  Abbreviation schedule_unbox_with_types_refines_observably :=
    schedule_unbox_with_types_refines_observably (only parsing).
  Abbreviation schedule_unbox_with_types_refines_observably_local :=
    schedule_unbox_with_types_refines_observably_local (only parsing).
  Abbreviation schedule_unbox_with_types_refines_up_to_heap :=
    schedule_unbox_with_types_refines_up_to_heap (only parsing).
  Abbreviation schedule_unbox_with_types_refines_up_to_heap_local :=
    schedule_unbox_with_types_refines_up_to_heap_local (only parsing).
  Abbreviation schedule_unbox_fixed_with_types_observably_nr :=
    schedule_unbox_fixed_with_types_observably_nr (only parsing).
  Abbreviation schedule_unbox_fixed_with_types_local_nr :=
    schedule_unbox_fixed_with_types_local_nr (only parsing).
  Abbreviation schedule_repr_fixed_with_types_observably_nr :=
    schedule_repr_fixed_with_types_observably_nr (only parsing).
  Abbreviation schedule_repr_fixed_with_types_local_nr :=
    schedule_repr_fixed_with_types_local_nr (only parsing).
  Abbreviation schedule_unbox_nr_ind_with_types_observably :=
    schedule_unbox_nr_ind_with_types_observably (only parsing).
  Abbreviation schedule_unbox_nr_ind_with_types_local :=
    schedule_unbox_nr_ind_with_types_local (only parsing).
  Abbreviation schedule_unbox_unit_never_with_types_observably :=
    schedule_unbox_unit_never_with_types_observably (only parsing).
  Abbreviation schedule_unbox_unit_never_with_types_local :=
    schedule_unbox_unit_never_with_types_local (only parsing).
End TSR.
Module CST.
  Import FlambdaReaperUnboxingRefinesClosuresScheduleTypesProofs.
  Abbreviation schedule_repr_calls_with_types_observably :=
    schedule_repr_calls_with_types_observably (only parsing).
  Abbreviation schedule_repr_calls_with_types_local :=
    schedule_repr_calls_with_types_local (only parsing).
End CST.

Theorem sched_aged_repr_calls_with_types_observably :
  sched_aged_repr_calls_with_types_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (CST.schedule_repr_calls_with_types_observably flag is_local u e T
         cannot_change dominated to_unbox tcr preserve_direct_calls nr H1 H2 H3
         H4 H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15).
Qed.

Theorem sched_aged_repr_calls_with_types_local :
  sched_aged_repr_calls_with_types_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (CST.schedule_repr_calls_with_types_local flag is_local u e T
         cannot_change dominated to_unbox tcr preserve_direct_calls nr H1 H2 H3
         H4 H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15).
Qed.

Theorem sched_aged_unbox_with_types_refines_observably :
  sched_aged_unbox_with_types_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox
    preserve_direct_calls age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_with_types_refines_observably flag is_local u e T
         cannot_change dominated to_unbox preserve_direct_calls H1 H2 H3 H4 H5
         H6 H7 H8 H9 H10 H11 H12 H13).
Qed.

Theorem sched_aged_unbox_with_types_refines_observably_local :
  sched_aged_unbox_with_types_refines_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox
    preserve_direct_calls age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_with_types_refines_observably_local flag
         is_local u e
         T cannot_change dominated to_unbox preserve_direct_calls H1 H2 H3 H4 H5
         H6 H7 H8 H9 H10 H11 H12 H13).
Qed.

Theorem sched_aged_unbox_with_types_refines_up_to_heap :
  sched_aged_unbox_with_types_refines_up_to_heap_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox
    preserve_direct_calls age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    Hdef.
  apply (CAU.refines_up_to_heap_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_with_types_refines_up_to_heap flag is_local u e T
         cannot_change dominated to_unbox preserve_direct_calls H1 H2 H3 H4 H5
         H6 H7 H8 H9 H10 H11 H12 H13).
Qed.

Theorem sched_aged_unbox_with_types_refines_up_to_heap_local :
  sched_aged_unbox_with_types_refines_up_to_heap_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox
    preserve_direct_calls age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    Hdef.
  apply (CAU.refines_up_to_heap_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_with_types_refines_up_to_heap_local flag
         is_local u e
         T cannot_change dominated to_unbox preserve_direct_calls H1 H2 H3 H4 H5
         H6 H7 H8 H9 H10 H11 H12 H13).
Qed.

Theorem sched_aged_unbox_fixed_with_types_observably_nr :
  sched_aged_unbox_fixed_with_types_observably_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_fixed_with_types_observably_nr flag is_local u e T
         cannot_change dominated to_unbox preserve_direct_calls nr H1 H2 H3 H4
         H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15).
Qed.

Theorem sched_aged_unbox_fixed_with_types_local_nr :
  sched_aged_unbox_fixed_with_types_local_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_fixed_with_types_local_nr flag is_local u e T
         cannot_change dominated to_unbox preserve_direct_calls nr H1 H2 H3 H4
         H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15).
Qed.

Theorem sched_aged_repr_fixed_with_types_observably_nr :
  sched_aged_repr_fixed_with_types_observably_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_repr_fixed_with_types_observably_nr flag is_local u e T
         cannot_change dominated to_unbox tcr preserve_direct_calls nr H1 H2 H3
         H4 H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15).
Qed.

Theorem sched_aged_repr_fixed_with_types_local_nr :
  sched_aged_repr_fixed_with_types_local_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox tcr
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_repr_fixed_with_types_local_nr flag is_local u e T
         cannot_change dominated to_unbox tcr preserve_direct_calls nr H1 H2 H3
         H4 H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15).
Qed.

Theorem sched_aged_unbox_nr_ind_with_types_observably :
  sched_aged_unbox_nr_ind_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 H16 H17 H18 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_nr_ind_with_types_observably flag is_local u e T T1
         cannot_change dominated to_unbox preserve_direct_calls nr H1 H2 H3 H4
         H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15 H16 H17 H18).
Qed.

Theorem sched_aged_unbox_nr_ind_with_types_local :
  sched_aged_unbox_nr_ind_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox
    preserve_direct_calls nr age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13
    H14 H15 H16 H17 H18 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_nr_ind_with_types_local flag is_local u e T T1
         cannot_change dominated to_unbox preserve_direct_calls nr H1 H2 H3 H4
         H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15 H16 H17 H18).
Qed.

Theorem sched_aged_unbox_unit_never_with_types_observably :
  sched_aged_unbox_unit_never_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox
    preserve_direct_calls age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13 H14
    H15 H16 H17 H18 H19 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_unit_never_with_types_observably flag is_local u e T
         T1 cannot_change dominated to_unbox preserve_direct_calls H1 H2 H3 H4
         H5 H6 H7 H8 H9 H10 H11 H12 H13 H14 H15 H16 H17 H18 H19).
Qed.

Theorem sched_aged_unbox_unit_never_with_types_local :
  sched_aged_unbox_unit_never_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox
    preserve_direct_calls age_of H1 H2 H3 H4 H5 H6 H7 H8 H9 H10 H11 H12 H13 H14
    H15 H16 H17 H18 H19 Hdef.
  apply (refines_observably_aged_of_defined age_of); [ | exact Hdef ].
  exact (TSR.schedule_unbox_unit_never_with_types_local flag is_local u e T T1
         cannot_change dominated to_unbox preserve_direct_calls H1 H2 H3 H4 H5
         H6 H7 H8 H9 H10 H11 H12 H13 H14 H15 H16 H17 H18 H19).
Qed.

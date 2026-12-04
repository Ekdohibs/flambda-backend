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

(* The proofs of FlambdaReaperUnboxingRefinesCallsHeapScheduleSpec.v.
   Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaReaperTypesSpec.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing FlambdaReaperLeast
  FlambdaReaperLeastSpec FlambdaUnusedStaticsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec FlambdaReaperTypes
  FlambdaReaperUnboxingRefinesCallsHeapSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaStaticsInScopeSpec FlambdaReaperNeverReturnsSpec
  FlambdaReaperFlowProofs FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesHeapProofs
  FlambdaReaperUnboxingRefinesNeverProofs
  FlambdaReaperUnboxingRefinesUnitFlowProofs FlambdaReaperTypesProofs.
From OxCamlFlambda2 Require Import FlambdaReaperUnboxingRefinesCallsHeapProofs
  FlambdaReaperScheduleSpec FlambdaReaperUnboxingRefinesCallsHeapScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperTypesScheduleRebuildProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module TSR.
  Import FlambdaReaperTypesScheduleRebuildProofs.
  Abbreviation schedule_cc_with_types_refines_up_to_heap_local :=
    schedule_cc_with_types_refines_up_to_heap_local (only parsing).
End TSR.

Theorem schedule_unbox_fixed_with_types_heap_local_nr :
  schedule_unbox_fixed_with_types_heap_local_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hcalls
    Hcheck.
  apply (URHP.refines_up_to_heap_refines _
           (State (rebuild_unit_cc_with_types_from_tables is_local
                     (traverse_unit flag u e) T [] cannot_change
                     (unit_code_deps flag u e) b e)
              [] [] empty_static_env empty_heap no_reads)).
  - exact (TSR.schedule_cc_with_types_refines_up_to_heap_local flag is_local u
             e T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
             Hone Hclosed Hlrs Hexact Hccc Hwid).
  - exact (rebuild_unbox_fixed_with_types_cc_heap_nr flag is_local u e T
             cannot_change dominated to_unbox b nr Hslots Hfrag Hdist Hclosed
             Hcalls Hcheck).
Qed.

Theorem schedule_unbox_fixed_with_types_up_to_heap_nr :
  schedule_unbox_fixed_with_types_up_to_heap_nr_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hcalls Hcheck.
  exact (schedule_unbox_fixed_with_types_heap_local_nr flag is_local u e T
           cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hcalls Hcheck).
Qed.

Theorem schedule_unbox_nr_ind_with_types_heap_local :
  schedule_unbox_nr_ind_with_types_heap_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcheck.
  apply (URHP.refines_up_to_heap_refines _
           (State (first_rebuild_with_types flag is_local u e T
                     cannot_change b)
              [] [] empty_static_env empty_heap no_reads)).
  - exact (TSR.schedule_cc_with_types_refines_up_to_heap_local flag is_local u
             e T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
             Hone Hclosed Hlrs Hexact Hccc Hwid).
  - exact (rebuild_unbox_nr_ind_with_types_cc_heap flag is_local u e T T1
             cannot_change dominated to_unbox b nr Hslots Hfrag Hdist Hclosed
             Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck).
Qed.

Theorem schedule_unbox_nr_ind_with_types_up_to_heap :
  schedule_unbox_nr_ind_with_types_up_to_heap_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (schedule_unbox_nr_ind_with_types_heap_local flag is_local u e T T1
           cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck).
Qed.

Theorem schedule_unbox_unit_never_with_types_heap_local :
  schedule_unbox_unit_never_with_types_heap_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind_with_types_heap_local flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (UFP.unit_never_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

Theorem schedule_unbox_unit_never_with_types_up_to_heap :
  schedule_unbox_unit_never_with_types_up_to_heap_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind_with_types_up_to_heap flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hproj Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (UFP.unit_never_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

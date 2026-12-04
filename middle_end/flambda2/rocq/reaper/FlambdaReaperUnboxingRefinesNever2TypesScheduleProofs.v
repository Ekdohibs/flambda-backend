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

(* The proofs of FlambdaReaperUnboxingRefinesNever2TypesScheduleSpec.v:
   those of FlambdaReaperUnboxingRefinesNever2TypesProofs.v, with the
   rebuild with types and changes of calling convention for the tables of
   the schedule (FlambdaReaperTypesScheduleRebuildProofs.v). Nothing here
   needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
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
  FlambdaReaperUnboxingRefinesCallsHeapSpec
  FlambdaReaperUnboxingRefinesNever2Spec
  FlambdaReaperUnboxingRefinesNever2TypesSpec FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesNever2TypesScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaStaticsInScopeSpec FlambdaReaperNeverReturnsSpec
  FlambdaReaperFlowProofs FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesHeapProofs
  FlambdaReaperUnboxingRefinesNever2Proofs
  FlambdaReaperUnboxingRefinesNever2TypesProofs
  FlambdaReaperTypesScheduleRebuildProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module URP.
  Import FlambdaReaperUnboxingRefinesProofs.
  Abbreviation refines_observably_refines :=
    refines_observably_refines (only parsing).
End URP.
Module URHP.
  Import FlambdaReaperUnboxingRefinesHeapProofs.
  Abbreviation refines_up_to_heap_refines :=
    refines_up_to_heap_refines (only parsing).
End URHP.
Module N2P.
  Import FlambdaReaperUnboxingRefinesNever2Proofs.
  Abbreviation unit_never2_covered := unit_never2_covered (only parsing).
End N2P.
Module TSR.
  Import FlambdaReaperTypesScheduleRebuildProofs.
  Abbreviation schedule_cc_with_types_refines_observably_local :=
    schedule_cc_with_types_refines_observably_local (only parsing).
  Abbreviation schedule_cc_with_types_refines_up_to_heap_local :=
    schedule_cc_with_types_refines_up_to_heap_local (only parsing).
End TSR.
Module N2T.
  Import FlambdaReaperUnboxingRefinesNever2TypesProofs.
  Abbreviation rebuild_unbox_nr_ind2_with_types_refines_cc :=
    rebuild_unbox_nr_ind2_with_types_refines_cc (only parsing).
  Abbreviation rebuild_unbox_nr_ind2_with_types_cc_heap :=
    rebuild_unbox_nr_ind2_with_types_cc_heap (only parsing).
End N2T.

Theorem schedule_unbox_nr_ind2_with_types_local :
  schedule_unbox_nr_ind2_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (URP.refines_observably_refines _ _ _
           (TSR.schedule_cc_with_types_refines_observably_local flag is_local
             u e
              T [] cannot_change b Hsched Hslots Hfrag Hany Hrk Hwf Hdist
              Hone Hclosed Hlrs Hexact Hccc Hwid)
           (N2T.rebuild_unbox_nr_ind2_with_types_refines_cc flag is_local u e
             T T1
              cannot_change dominated to_unbox b nr Hslots Hfrag Hdist Hclosed
              Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck)).
Qed.

Theorem schedule_unbox_nr_ind2_with_types_observably :
  schedule_unbox_nr_ind2_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (schedule_unbox_nr_ind2_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck).
Qed.

Theorem schedule_unbox_unit_never2_with_types_local :
  schedule_unbox_unit_never2_with_types_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind2_with_types_local flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (N2P.unit_never2_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

Theorem schedule_unbox_unit_never2_with_types_observably :
  schedule_unbox_unit_never2_with_types_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind2_with_types_observably flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hproj Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (N2P.unit_never2_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

Theorem schedule_unbox_nr_ind2_with_types_heap_local :
  schedule_unbox_nr_ind2_with_types_heap_local_statement.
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
  - exact (N2T.rebuild_unbox_nr_ind2_with_types_cc_heap flag is_local u e T T1
             cannot_change dominated to_unbox b nr Hslots Hfrag Hdist Hclosed
             Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck).
Qed.

Theorem schedule_unbox_nr_ind2_with_types_up_to_heap :
  schedule_unbox_nr_ind2_with_types_up_to_heap_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b nr Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck.
  exact (schedule_unbox_nr_ind2_with_types_heap_local flag is_local u e T T1
           cannot_change dominated to_unbox b nr Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1 Hcalls Hcheck).
Qed.

Theorem schedule_unbox_unit_never2_with_types_heap_local :
  schedule_unbox_unit_never2_with_types_heap_local_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind2_with_types_heap_local flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hfrag Hany Hrk
           Hwf Hdist Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (N2P.unit_never2_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

Theorem schedule_unbox_unit_never2_with_types_up_to_heap :
  schedule_unbox_unit_never2_with_types_up_to_heap_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox b Hsched
    Hslots Hproj Hfrag Hany Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid
    Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck.
  exact (schedule_unbox_nr_ind2_with_types_up_to_heap flag is_local u e T T1
           cannot_change dominated to_unbox b _ Hsched Hslots Hproj Hfrag Hany
           Hrk Hwf Hdist Hone Hclosed Hexact Hccc Hwid Hfrag1 Hclosed1 Hlrs1
           (N2P.unit_never2_covered _ _ _ _ _ _ _ _ _ e Hcalls Hcov) Hcheck).
Qed.

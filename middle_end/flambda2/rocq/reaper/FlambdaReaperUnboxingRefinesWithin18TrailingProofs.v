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
(* The proofs of FlambdaReaperUnboxingRefinesWithin18TrailingSpec.v.
   Nothing here needs review: those of
   FlambdaReaperUnboxingRefinesWithin17CcProofs.v and
   FlambdaReaperUnboxingRefinesWithin17RetProofs.v (the lemmas [_g] over
   [tables_ok]), given that the tables of the schedule pass [tables_ok]
   (FlambdaReaperUnboxingRefinesWithin18ValuedProofs.sched_tables_ok). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec
  FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin17CcSimProofs
  FlambdaReaperUnboxingRefinesWithin17CcUnitProofs
  FlambdaReaperUnboxingRefinesWithin17CcSpec
  FlambdaReaperUnboxingRefinesWithin17CcProofs
  FlambdaReaperUnboxingRefinesWithin17RetSpec
  FlambdaReaperUnboxingRefinesWithin17RetIndProofs
  FlambdaReaperUnboxingRefinesWithin17RetProofs FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin18TrailingSpec.
From OxCamlFlambda2 Require Import FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaBindersSpec FlambdaWellKindedSpec FlambdaReaperFlowSpec
  FlambdaReaperRebuildSpec FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin16Spec.
From OxCamlFlambda2 Require FlambdaReaperSolutionProofs
  FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs
  FlambdaReaperUnboxingRefinesWithin17Proofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W18V.
  Import FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
  Abbreviation sched_tables_ok := sched_tables_ok (only parsing).
End W18V.
Module W17CP.
  Import FlambdaReaperUnboxingRefinesWithin17CcProofs.
  Abbreviation cc_trailing_analysis_within_g :=
    cc_trailing_analysis_within_g (only parsing).
  Abbreviation cc_trailing_ret_wk_refines_observably_g :=
    cc_trailing_ret_wk_refines_observably_g (only parsing).
  Abbreviation cc_trailing_never_ret_wk_refines_observably_g :=
    cc_trailing_never_ret_wk_refines_observably_g (only parsing).
End W17CP.
Module W17RP.
  Import FlambdaReaperUnboxingRefinesWithin17RetProofs.
  Abbreviation ret_trailing_analysis_within_g :=
    ret_trailing_analysis_within_g (only parsing).
  Abbreviation ret_trailing_ret_wk_refines_observably_g :=
    ret_trailing_ret_wk_refines_observably_g (only parsing).
End W17RP.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem sched_cc_trailing_analysis_within :
  sched_cc_trailing_analysis_within_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Htc Hco Hpr HL Hup.
  exact (W17CP.cc_trailing_analysis_within_g flag u e T cannot_change pdc Hpu
           Htc Hco Hpr (W18V.sched_tables_ok _ _ HL) Hup).
Qed.

Theorem sched_cc_trailing_ret_wk_observably :
  sched_cc_trailing_ret_wk_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany Hrk
    Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck Hwk.
  exact (W17CP.cc_trailing_ret_wk_refines_observably_g flag u e T cannot_change
           dominated to_unbox pdc nr slots Hfrag Hany Hrk Hwf Hone Hexact Hccc
           Hwid Hfrag1 Hpu Htc Hco Hpr (W18V.sched_tables_ok _ _ HL) Hup Hcalls
           Hcheck Hwk).
Qed.

Theorem sched_cc_trailing_never_ret_wk :
  sched_cc_trailing_never_ret_wk_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc slots Hfrag Hany Hrk
    Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck Hwk.
  exact (W17CP.cc_trailing_never_ret_wk_refines_observably_g flag u e T
           cannot_change dominated to_unbox pdc slots Hfrag Hany Hrk Hwf Hone
           Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr (W18V.sched_tables_ok _ _ HL)
           Hup Hcalls Hcheck Hwk).
Qed.

Theorem sched_ret_trailing_analysis_within :
  sched_ret_trailing_analysis_within_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Htc Hco Hpr HL Hup.
  exact (W17RP.ret_trailing_analysis_within_g flag u e T cannot_change pdc Hpu
           Htc Hco Hpr (W18V.sched_tables_ok _ _ HL) Hup).
Qed.

Theorem sched_ret_trailing_ret_wk_observably :
  sched_ret_trailing_ret_wk_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany Hrk
    Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck Hwk.
  exact (W17RP.ret_trailing_ret_wk_refines_observably_g flag u e T cannot_change
           dominated to_unbox pdc nr slots Hfrag Hany Hrk Hwf Hone Hexact Hccc
           Hwid Hfrag1 Hpu Htc Hco Hpr (W18V.sched_tables_ok _ _ HL) Hup Hcalls
           Hcheck Hwk).
Qed.

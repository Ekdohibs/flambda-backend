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

(* The proofs of FlambdaReaperTypesScheduleUnboxedSpec.v: those of the
   statements of FlambdaReaperTypesProofs.v on the result types of
   unboxed variables, with the lemmas of its section [Unboxed_sound],
   which are stated there of [types_facts], for the tables of the
   schedule ([types_facts_of_schedule]). Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs
  FlambdaReaperScheduleSpec FlambdaReaperScheduleLocalSpec
  FlambdaReaperTypesScheduleProofs FlambdaReaperTypesScheduleUnboxedSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperTypesScheduleLocalProofs.
Import ListNotations.

Module TSL.
  Import FlambdaReaperTypesScheduleLocalProofs.
  Abbreviation types_facts_of_schedule_local :=
    types_facts_of_schedule_local (only parsing).
End TSL.

(* The two lemmas of the section [Unboxed_sound] of
   FlambdaReaperTypesProofs.v that other files use, of [types_facts],
   under the names that this file gave them in earlier versions. *)
Abbreviation rewrite_unboxed_result_type_sound_at :=
  FlambdaReaperTypesProofs.rewrite_unboxed_result_type_sound_at_tf
  (only parsing).
Abbreviation rewrite_unboxed_result_type_sound_in :=
  FlambdaReaperTypesProofs.rewrite_unboxed_result_type_sound_in_tf
  (only parsing).

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_unboxed_result_type_sound :
  schedule_unboxed_result_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unboxed_result_type_sound_landed :
  schedule_unboxed_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unaliased_unboxed_result_type_sound :
  schedule_unaliased_unboxed_result_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_unboxed_result_type_sound_landed :
  schedule_unaliased_unboxed_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (types_facts_of_schedule is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unboxed_result_type_sound_local :
  schedule_unboxed_result_type_sound_local_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unboxed_result_type_sound_local_landed :
  schedule_unboxed_result_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' false);
    try eassumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unaliased_unboxed_result_local :
  schedule_unaliased_unboxed_result_local_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in all_fixes eq_refl
            (or_introl eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_unboxed_result_local_landed :
  schedule_unaliased_unboxed_result_local_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox e tenv canon statics statics'
    valuation valuation' code_var type_var fields v v_mid ws Hsched Hlocal
    Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies Huses Hlk Hv Hrv Hws.
  pose proof (TSL.types_facts_of_schedule_local is_local F T Hsched) as Hle.
  eapply (rewrite_unboxed_result_type_sound_in landed_fixes eq_refl
            (or_intror eq_refl) eq_refl eq_refl is_local F T sets tenv canon
            statics statics' valuation valuation' true);
    try eassumption.
  intros _. exact Hwhole.
Qed.

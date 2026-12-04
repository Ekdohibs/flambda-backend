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

(* The proofs of FlambdaReaperTypesUsedValuesScheduleSpec.v. Nothing here
   needs review. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaHeapSpec
  FlambdaPrimitiveProofs
  FlambdaSemanticsSpec FlambdaSemanticsProofs FlambdaWellFormedSpec
  FlambdaWellKindedSpec FlambdaWellKindedProofs FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperSolutionSpec
  FlambdaReaperRebuild FlambdaReaperFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperLocalFields FlambdaReaperTypes FlambdaReaperTypesSpec
  FlambdaReaperTypesTermSpec FlambdaReaperTypesUsedValuesSpec
  FlambdaReaperSolutionProofs.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec FlambdaReaperRebuildProofs
  FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperLocalFieldsProofs
  FlambdaReaperClosuresExactProofs FlambdaClosuresProofs
  FlambdaReaperTypesProofs FlambdaReaperTypesTermProofs FlambdaReaperUnboxing.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaEnvAliases.
From OxCamlFlambda2Types Require FlambdaTypingEnvProofs
  FlambdaTypeGrammarProofs FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliasesProofs FlambdaBindingTime.
From OxCamlFlambda2 Require Import FlambdaReaperTypesUsedValuesProofs
  FlambdaReaperScheduleSpec FlambdaReaperScheduleLocalSpec
  FlambdaReaperTypesUsedValuesScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperScheduleProofs
  FlambdaReaperScheduleLocalProofs FlambdaReaperTypesScheduleProofs
  FlambdaReaperTypesScheduleLocalProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module S.
  Import FlambdaReaperScheduleProofs.
  Abbreviation schedule_field_used_exact :=
    schedule_field_used_exact (only parsing).
End S.
Module SL.
  Import FlambdaReaperScheduleLocalProofs.
  Abbreviation schedule_local_field_used_exact :=
    schedule_local_field_used_exact (only parsing).
  Abbreviation schedule_local_checks :=
    schedule_local_checks (only parsing).
End SL.
Module TS.
  Import FlambdaReaperTypesScheduleProofs.
  Abbreviation schedule_exported_types_sound_gen :=
    schedule_exported_types_sound_gen (only parsing).
  Abbreviation schedule_exported_unaliased_types_sound_gen :=
    schedule_exported_unaliased_types_sound_gen (only parsing).
End TS.
Module TSL.
  Import FlambdaReaperTypesScheduleLocalProofs.
  Abbreviation schedule_exported_types_sound_local :=
    schedule_exported_types_sound_local (only parsing).
  Abbreviation schedule_exported_types_sound_local_landed :=
    schedule_exported_types_sound_local_landed (only parsing).
  Abbreviation schedule_unaliased_types_sound_local :=
    schedule_unaliased_types_sound_local (only parsing).
  Abbreviation schedule_unaliased_types_sound_local_landed :=
    schedule_unaliased_types_sound_local_landed (only parsing).
End TSL.
Module TPS.
  Import FlambdaReaperTypesProofs.
  Abbreviation fixes_sound := fixes_sound (only parsing).
  Abbreviation all_fixes_sound := all_fixes_sound (only parsing).
  Abbreviation landed_fixes_sound := landed_fixes_sound (only parsing).
End TPS.

Lemma sched_used_term_gen (fx : fixes) :
  TPS.fixes_sound fx -> schedule_types_end_to_end_used_term_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  apply (TS.schedule_exported_types_sound_gen fx Hfx flag is_local u e T b
           sets tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hsched Hsets);
    try assumption.
  exact (exit_relation_used_term flag is_local u e T b Hlocal Hslots Hfrag
           Hdc Hrk Hwf Hexits (proj2 Hsched)
           (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals).
Qed.

Lemma sched_unaliased_used_term_gen (fx : fixes) :
  TPS.fixes_sound fx -> schedule_unaliased_types_end_to_end_used_term_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  apply (TS.schedule_exported_unaliased_types_sound_gen
           fx Hfx flag is_local u e T b
           sets tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hsched Hsets);
    try assumption.
  exact (exit_relation_whole_used_term flag is_local u e T b Hlocal Hslots Hfrag
           Hdc Hrk Hwf Hexits (proj2 Hsched)
           (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals).
Qed.

Theorem schedule_types_end_to_end_used_term :
  schedule_types_end_to_end_used_term_statement.
Proof. exact (sched_used_term_gen _ TPS.all_fixes_sound). Qed.

Theorem schedule_types_end_to_end_used_term_landed :
  schedule_types_end_to_end_used_term_landed_statement.
Proof. exact (sched_used_term_gen _ TPS.landed_fixes_sound). Qed.

Theorem schedule_unaliased_types_end_to_end_used_term :
  schedule_unaliased_types_end_to_end_used_term_statement.
Proof. exact (sched_unaliased_used_term_gen _ TPS.all_fixes_sound). Qed.

Theorem schedule_unaliased_types_end_to_end_used_term_landed :
  schedule_unaliased_types_end_to_end_used_term_landed_statement.
Proof. exact (sched_unaliased_used_term_gen _ TPS.landed_fixes_sound). Qed.

Theorem schedule_types_end_to_end_used_term_local :
  schedule_types_end_to_end_used_term_local_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals
    Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched)
    as [Hcheck Hlrs].
  apply (TSL.schedule_exported_types_sound_local
           flag is_local u e T b sets tenv canon
           valuation valuation' n s k vs hp rd sym allocated Hlocal Hsched
           Hsets);
    try assumption.
  exact (exit_relation_used_term_local flag is_local u e T b Hlocal Hfrag Hdc
           Hrk Hwf Hexits Hcheck Hlrs
           (SL.schedule_local_field_used_exact is_local _ T Hsched)
           Honce Hvals).
Qed.

Theorem schedule_types_end_to_end_used_term_local_landed :
  schedule_types_end_to_end_used_term_local_landed_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals
    Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched)
    as [Hcheck Hlrs].
  apply (TSL.schedule_exported_types_sound_local_landed
           flag is_local u e T b sets tenv
           canon valuation valuation' n s k vs hp rd sym allocated Hlocal
           Hsched Hsets);
    try assumption.
  exact (exit_relation_used_term_local flag is_local u e T b Hlocal Hfrag Hdc
           Hrk Hwf Hexits Hcheck Hlrs
           (SL.schedule_local_field_used_exact is_local _ T Hsched)
           Honce Hvals).
Qed.

Theorem schedule_unaliased_types_end_to_end_used_term_local :
  schedule_unaliased_types_end_to_end_used_term_local_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals
    Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched)
    as [Hcheck Hlrs].
  apply (TSL.schedule_unaliased_types_sound_local flag is_local u e T b sets
           tenv canon valuation valuation' n s k vs hp rd sym allocated Hlocal
           Hsched Hsets);
    try assumption.
  exact (exit_relation_whole_used_term_local flag is_local u e T b Hlocal
           Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs
           (SL.schedule_local_field_used_exact is_local _ T Hsched)
           Honce Hvals).
Qed.

Theorem schedule_unaliased_end_to_end_used_term_local_landed :
  schedule_unaliased_end_to_end_used_term_local_landed_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals
    Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched)
    as [Hcheck Hlrs].
  apply (TSL.schedule_unaliased_types_sound_local_landed flag is_local u e T b
           sets tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hsched Hsets);
    try assumption.
  exact (exit_relation_whole_used_term_local flag is_local u e T b Hlocal
           Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs
           (SL.schedule_local_field_used_exact is_local _ T Hsched)
           Honce Hvals).
Qed.

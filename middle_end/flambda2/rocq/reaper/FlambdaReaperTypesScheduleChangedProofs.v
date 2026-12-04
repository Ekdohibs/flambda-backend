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

(* The proofs of FlambdaReaperTypesScheduleChangedSpec.v: those of the
   statements of FlambdaReaperTypesProofs.v on the closure types of the
   sets whose representation changes, with the lemmas of its sections
   [Constructor_fields] to [Unstored], which are stated there of
   [types_facts], for the tables of the schedule
   ([types_facts_of_schedule]). Nothing here needs review. *)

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
  FlambdaReaperTypesScheduleProofs FlambdaReaperTypesScheduleUnboxedProofs
  FlambdaReaperTypesScheduleChangedSpec.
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
  FlambdaReaperUnboxingRefinesClosuresSimProofs FlambdaReaperUnboxingProofs
  FlambdaReaperTypesScheduleLocalProofs.
Import ListNotations.

Module TSL.
  Import FlambdaReaperTypesScheduleLocalProofs.
  Abbreviation types_facts_of_schedule_local :=
    types_facts_of_schedule_local (only parsing).
End TSL.

(* The lemma of the section [Constructor_fields] of
   FlambdaReaperTypesProofs.v that another file uses, of [types_facts],
   under the name that this file gave it in earlier versions. *)
Abbreviation gfoc_used := FlambdaReaperTypesProofs.gfoc_used_tf
  (only parsing).

(* The closure types for every value, wherever the closures that change
   are held: the induction of [Changed_sound], from a value at a node
   ([rel_of_rc]), for [rebuilt_changed]. *)
Theorem schedule_stored_type_sound : schedule_stored_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u all_fixes eq_refl (or_introl eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots) fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.

Theorem schedule_stored_type_sound_landed :
  schedule_stored_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u landed_fixes eq_refl (or_intror eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots) fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.

(* The statements with [changed_unstored], as corollaries. *)
Theorem schedule_changed_type_sound : schedule_changed_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Henv Hfrag Halloc Hst Hwhole Hcopies Hunst Hreprs Hnoslots Ht Hcis Hrv
    Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound is_local F T sets dominated to_unbox tcr e
           tenv canon statics statics' valuation valuation' fuel m t n v v'
           Hleast Hlocal Hsets Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hreprs Hnoslots Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_changed_type_sound_landed :
  schedule_changed_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Henv Hfrag Halloc Hst Hwhole Hcopies Hunst Hreprs Hnoslots Ht Hcis Hrv
    Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound_landed is_local F T sets dominated to_unbox
           tcr e tenv canon statics statics' valuation valuation' fuel m t n v
           v' Hleast Hlocal Hsets Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hreprs Hnoslots Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

(* The closure types for every value, the representations keeping value
   slots. *)
Theorem schedule_stored_type_sound_slots :
  schedule_stored_type_sound_slots_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u all_fixes eq_refl (or_introl eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e
                     Hle Hkinds Hmut Hdomc Huses)
                  fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.

Theorem schedule_stored_type_sound_slots_landed :
  schedule_stored_type_sound_slots_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (proj1 (rewrite_sound_u landed_fixes eq_refl (or_intror eq_refl) eq_refl
                  eq_refl is_local F T sets tenv canon statics statics'
                  valuation valuation' true _ _ _
                  (rebuilt_changed_static_closed _ _ _) Hc Hle Hlocal
                  Hsets Henv Hfrag Halloc Hst
                  (statics_changed_none _ _ _ _ _) Hcopies
                  (fun _ => Hwhole) Hreprs
                  (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e
                     Hle Hkinds Hmut Hdomc Huses)
                  fuel)
           m t v v' Ht
           (rel_of_rc is_local F T statics statics' _ _
              (rebuilt_changed_static_closed _ _ _) Hc
              (statics_changed_none _ _ _ _ _) m n v v' Hrv Hat)
           Hsat).
Qed.

Theorem schedule_static_type_sound : schedule_static_type_sound_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  apply (static_type_sound_gen all_fixes eq_refl (or_introl eq_refl) eq_refl
           eq_refl is_local F T sets tenv canon statics statics' valuation
           valuation' _ _ fuel m t n v v');
    try assumption.
  { exact (types_facts_of_schedule _ _ _ Hleast). }
  exact (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots).
Qed.

Theorem schedule_static_type_sound_landed :
  schedule_static_type_sound_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Henv
    Hfrag Halloc Hst Hwhole Hcopies Hreprs Hnoslots Ht Hrv Hat Hsat.
  apply (static_type_sound_gen landed_fixes eq_refl (or_intror eq_refl)
           eq_refl eq_refl is_local F T sets tenv canon statics statics'
           valuation valuation' _ _ fuel m t n v v');
    try assumption.
  { exact (types_facts_of_schedule _ _ _ Hleast). }
  exact (reprs_leaves_ok_of_no_slots is_local F T _ _ Hnoslots).
Qed.

Theorem schedule_static_type_sound_slots :
  schedule_static_type_sound_slots_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  apply (static_type_sound_gen all_fixes eq_refl (or_introl eq_refl) eq_refl
           eq_refl is_local F T sets tenv canon statics statics' valuation
           valuation' _ _ fuel m t n v v');
    try assumption.
  { exact (types_facts_of_schedule _ _ _ Hleast). }
  apply (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e);
    try assumption.
  exact (types_facts_of_schedule _ _ _ Hleast).
Qed.

Theorem schedule_static_type_sound_slots_landed :
  schedule_static_type_sound_slots_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hleast Hlocal Hsets Hkinds
    Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht Hrv Hat
    Hsat.
  apply (static_type_sound_gen landed_fixes eq_refl (or_intror eq_refl)
           eq_refl eq_refl is_local F T sets tenv canon statics statics'
           valuation valuation' _ _ fuel m t n v v');
    try assumption.
  { exact (types_facts_of_schedule _ _ _ Hleast). }
  apply (unit_reprs_leaves_ok is_local F T dominated to_unbox tcr e);
    try assumption.
  exact (types_facts_of_schedule _ _ _ Hleast).
Qed.

(* The statements with [changed_unstored], as corollaries. *)
Theorem schedule_changed_type_sound_slots :
  schedule_changed_type_sound_slots_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Hkinds Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hunst Hreprs
    Ht Hcis Hrv Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound_slots is_local F T sets dominated to_unbox
           tcr e tenv canon statics statics' valuation valuation' fuel m t n v
           v' Hleast Hlocal Hsets Hkinds Hmut Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hreprs
           Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_changed_type_sound_slots_landed :
  schedule_changed_type_sound_slots_landed_statement.
Proof.
  intros is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hleast Hlocal Hsets
    Hkinds Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hunst Hreprs
    Ht Hcis Hrv Hat Hch Hsat.
  pose proof (types_facts_of_schedule is_local F T Hleast) as Hle.
  pose proof (tf_closed is_local F T Hle) as Hc.
  exact (schedule_stored_type_sound_slots_landed is_local F T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' fuel
           m t n v v' Hleast Hlocal Hsets Hkinds Hmut Henv Hfrag Halloc
           (statics_changed_of_unstored F T _ Hunst _ _ Hst)
           (sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hreprs
           Ht
           (rebuilt_changed_of_runs is_local F T _ Hc Hunst statics n v v_mid
              v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

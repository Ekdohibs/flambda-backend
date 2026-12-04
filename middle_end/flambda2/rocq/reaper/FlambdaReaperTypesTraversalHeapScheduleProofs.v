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

(* The proofs of FlambdaReaperTypesTraversalHeapScheduleSpec.v: those of
   FlambdaReaperTypesTraversalHeapProofs.v, from the statements without
   the heap for the tables of the schedule. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesHeapSpec
  FlambdaReaperTypesTraversalSpec FlambdaReaperTypesTraversalUnaliasedSpec
  FlambdaReaperTypesTraversalHeapSpec FlambdaReaperScheduleSpec
  FlambdaReaperScheduleLocalSpec FlambdaReaperTypesScheduleChangedSpec
  FlambdaReaperTypesTraversalHeapScheduleSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaTypingEnv FlambdaTypingEnvSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperTypesProofs
  FlambdaReaperTypesHeapProofs FlambdaReaperTypesTraversalProofs
  FlambdaReaperTypesTraversalUnaliasedProofs FlambdaReaperLeastProofs
  FlambdaReaperTypesTraversalHeapExitProofs
  FlambdaReaperTypesTraversalHeapProofs FlambdaReaperTypesScheduleProofs
  FlambdaReaperTypesScheduleLocalProofs FlambdaReaperTypesScheduleUnboxedProofs
  FlambdaReaperTypesScheduleChangedProofs
  FlambdaReaperTypesTraversalScheduleProofs FlambdaReaperScheduleLocalProofs
  FlambdaReaperTypesHeapScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module TP.
  Import FlambdaReaperTypesProofs.
  Abbreviation fixes_sound := fixes_sound (only parsing).
  Abbreviation all_fixes_sound := all_fixes_sound (only parsing).
  Abbreviation landed_fixes_sound := landed_fixes_sound (only parsing).
End TP.
Module THP.
  Import FlambdaReaperTypesHeapProofs.
  Abbreviation erase_kind := erase_kind (only parsing).
  Abbreviation type_satisfied_erase := type_satisfied_erase (only parsing).
  Abbreviation lookup_erase_slots := lookup_erase_slots (only parsing).
  Abbreviation closure_in_set_erase := closure_in_set_erase (only parsing).
  Abbreviation typing_env_satisfied_strictly_erase :=
    typing_env_satisfied_strictly_erase (only parsing).
  Abbreviation env_in_fragment_erase := env_in_fragment_erase (only parsing).
  Abbreviation statics_allocated_erase :=
    statics_allocated_erase (only parsing).
  Abbreviation statics_rebuilt_heap_erase :=
    statics_rebuilt_heap_erase (only parsing).
  Abbreviation static_sets_whole_erase :=
    static_sets_whole_erase (only parsing).
  Abbreviation copies_valued_erase := copies_valued_erase (only parsing).
  Abbreviation type_in_fragment_erase := type_in_fragment_erase (only parsing).
  Abbreviation rebuilt_value_heap_erase :=
    rebuilt_value_heap_erase (only parsing).
  Abbreviation lookup_erase_env := lookup_erase_env (only parsing).
  Abbreviation fields_rebuilt_map := fields_rebuilt_map (only parsing).
  Abbreviation lookup_erase_statics := lookup_erase_statics (only parsing).
  Abbreviation unaliased_types_end_to_end_term_heap_local_gen :=
    unaliased_types_end_to_end_term_heap_local_gen (only parsing).
  Abbreviation types_end_to_end_term_heap_local_gen :=
    types_end_to_end_term_heap_local_gen (only parsing).
  Abbreviation unaliased_types_end_to_end_term_heap_gen :=
    unaliased_types_end_to_end_term_heap_gen (only parsing).
  Abbreviation types_end_to_end_term_heap_gen :=
    types_end_to_end_term_heap_gen (only parsing).
End THP.
Module TT.
  Import FlambdaReaperTypesTraversalProofs.
  Abbreviation traversal_props_heap := traversal_props_heap (only parsing).
  Abbreviation block_fields_of_one_kind_traversal :=
    block_fields_of_one_kind_traversal (only parsing).
End TT.
Module TU.
  Import FlambdaReaperTypesTraversalUnaliasedProofs.
  Abbreviation closures_unaliased_traversal_heap :=
    closures_unaliased_traversal_heap (only parsing).
End TU.
Module THH.
  Import FlambdaReaperTypesTraversalHeapProofs.
  Abbreviation unboxed_values_erase := unboxed_values_erase (only parsing).
  Abbreviation Forall2_sat_unerase := Forall2_sat_unerase (only parsing).
  Abbreviation changed_at_erase := changed_at_erase (only parsing).
  Abbreviation closure_in_set_erase_not_none :=
    closure_in_set_erase_not_none (only parsing).
  Abbreviation statics_changed_heap_erase :=
    statics_changed_heap_erase (only parsing).
  Abbreviation static_sets_whole_unchanged_erase :=
    static_sets_whole_unchanged_erase (only parsing).
  Abbreviation rebuilt_changed_heap_erase :=
    rebuilt_changed_heap_erase (only parsing).
  Abbreviation statics_static_heap_erase :=
    statics_static_heap_erase (only parsing).
  Abbreviation rebuilt_static_changed_heap_erase :=
    rebuilt_static_changed_heap_erase (only parsing).
End THH.
Module TS.
  Import FlambdaReaperTypesScheduleProofs.
  Abbreviation types_facts := types_facts (only parsing).
  Abbreviation types_facts_of_schedule :=
    types_facts_of_schedule (only parsing).
End TS.
Module TSL.
  Import FlambdaReaperTypesScheduleLocalProofs.
  Abbreviation types_facts_of_schedule_local :=
    types_facts_of_schedule_local (only parsing).
End TSL.
Module TSU.
  Import FlambdaReaperTypesScheduleUnboxedProofs.
  Abbreviation rewrite_unboxed_result_type_sound_in :=
    rewrite_unboxed_result_type_sound_in (only parsing).
End TSU.
Module TSC.
  Import FlambdaReaperTypesScheduleChangedProofs.
  Abbreviation schedule_changed_type_sound_slots :=
    schedule_changed_type_sound_slots (only parsing).
  Abbreviation schedule_changed_type_sound_slots_landed :=
    schedule_changed_type_sound_slots_landed (only parsing).
  Abbreviation schedule_stored_type_sound_slots :=
    schedule_stored_type_sound_slots (only parsing).
  Abbreviation schedule_stored_type_sound_slots_landed :=
    schedule_stored_type_sound_slots_landed (only parsing).
  Abbreviation schedule_static_type_sound_slots :=
    schedule_static_type_sound_slots (only parsing).
  Abbreviation schedule_static_type_sound_slots_landed :=
    schedule_static_type_sound_slots_landed (only parsing).
End TSC.
Module TTS.
  Import FlambdaReaperTypesTraversalScheduleProofs.
  Abbreviation schedule_reprs_of_sets_derived :=
    schedule_reprs_of_sets_derived (only parsing).
  Abbreviation schedule_changed_closures_one_allocation_unaliased :=
    schedule_changed_closures_one_allocation_unaliased (only parsing).
End TTS.
Module SL.
  Import FlambdaReaperScheduleLocalProofs.
  Abbreviation schedule_local_checks :=
    schedule_local_checks (only parsing).
End SL.
Module THX.
  Import FlambdaReaperTypesTraversalHeapExitProofs.
  Abbreviation unbox_exit_heap := unbox_exit_heap (only parsing).
End THX.
Module THS.
  Import FlambdaReaperTypesHeapScheduleProofs.
  Abbreviation sched_types_end_to_end_term_heap_gen :=
    sched_types_end_to_end_term_heap_gen (only parsing).
  Abbreviation sched_unaliased_types_end_to_end_term_heap_gen :=
    sched_unaliased_types_end_to_end_term_heap_gen (only parsing).
  Abbreviation sched_types_end_to_end_term_heap_local_gen :=
    sched_types_end_to_end_term_heap_local_gen (only parsing).
  Abbreviation sched_unaliased_types_end_to_end_term_heap_local_gen :=
    sched_unaliased_types_end_to_end_term_heap_local_gen (only parsing).
End THS.

Local Abbreviation er := erase_locations.

Lemma changed_slots_heap_gen (fx : fixes) :
  schedule_changed_type_sound_slots_with fx ->
  schedule_rewrite_changed_sound_slots_heap_with fx.
Proof.
  intros Hnh is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v_mid v' Hsched Hlocal
    Hsets Hkinds Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hunst
    Hreprs Ht Hcis Hrv Hat Hch Hsat.
  apply (proj1 (THP.type_satisfied_erase statics' valuation' v' _)).
  exact (Hnh is_local F T sets dominated to_unbox tcr e tenv canon
           (erase_statics statics) (erase_statics statics')
           (erase_env valuation) (erase_env valuation') fuel m t n (er v)
           (er v_mid) (er v') Hsched Hlocal Hsets Hkinds Hmut
           (THP.typing_env_satisfied_strictly_erase _ _ _ Henv)
           (THP.env_in_fragment_erase _ _ _ Hfrag)
           (THP.statics_allocated_erase _ _ Halloc)
           (THP.statics_rebuilt_heap_erase _ _ _ _ _ Hst)
           (THP.static_sets_whole_erase _ _ _ Hwhole)
           (THP.copies_valued_erase _ _ _ _ Hcopies) Hdomc Huses Hunst Hreprs
           (THP.type_in_fragment_erase _ _ _ Ht)
           (THH.closure_in_set_erase_not_none _ _ Hcis)
           (THP.rebuilt_value_heap_erase _ _ _ _ _ _ Hrv) Hat
           (THH.changed_at_erase _ _ _ _ _ Hch)
           (proj2 (THP.type_satisfied_erase _ _ _ _) Hsat)).
Qed.

Theorem schedule_rewrite_changed_sound_slots_heap :
  schedule_rewrite_changed_sound_slots_heap_statement.
Proof.
  exact (changed_slots_heap_gen _ TSC.schedule_changed_type_sound_slots).
Qed.

Theorem schedule_rewrite_changed_sound_slots_heap_landed :
  schedule_rewrite_changed_sound_slots_heap_landed_statement.
Proof.
  exact (changed_slots_heap_gen _ TSC.schedule_changed_type_sound_slots_landed).
Qed.

Lemma unboxed_result_heap_gen (local loose : bool) (fx : fixes) :
  TP.fixes_sound fx -> schedule_unboxed_result_sound_heap_with local loose fx.
Proof.
  intros (Hb & Hf & Hr & Hn) is_local F T sets dominated to_unbox e tenv
    canon statics statics' valuation valuation' β code_var type_var fields v
    v_mid ws Hsched Hlocal Hsets Hkinds Henv Hfrag Halloc Hst Hwhole Hcopies
    Huses Hlk Hv Hrv Hws.
  assert (Hle : TS.types_facts is_local F T)
    by (destruct local;
        [ exact (TSL.types_facts_of_schedule_local is_local F T Hsched)
        | exact (TS.types_facts_of_schedule is_local F T Hsched) ]).
  apply THH.Forall2_sat_unerase.
  exact (TSU.rewrite_unboxed_result_type_sound_in fx Hb Hf Hr Hn is_local F T
           sets tenv canon (erase_statics statics) (erase_statics statics')
           (erase_env valuation) (erase_env valuation') loose dominated
           to_unbox e Hle Hlocal Hsets Hkinds
           (THP.typing_env_satisfied_strictly_erase _ _ _ Henv)
           (THP.env_in_fragment_erase _ _ _ Hfrag)
           (THP.statics_allocated_erase _ _ Halloc)
           (THP.statics_rebuilt_heap_erase _ _ _ _ _ Hst)
           (THP.copies_valued_erase _ _ _ _ Hcopies)
           (fun H => THP.static_sets_whole_erase _ _ _ (Hwhole H)) Huses
           code_var type_var fields (er v) (er v_mid) (map er ws) Hlk
           (eq_trans (THP.lookup_erase_env valuation type_var)
              (f_equal (option_map er) Hv))
           (THP.rebuilt_value_heap_erase _ _ _ _ _ _ Hrv)
           (THH.unboxed_values_erase _ _ _ Hws)).
Qed.

Theorem schedule_rewrite_unboxed_result_sound_heap :
  schedule_rewrite_unboxed_result_sound_heap_statement.
Proof. exact (unboxed_result_heap_gen false false _ TP.all_fixes_sound). Qed.

Theorem schedule_rewrite_unboxed_result_sound_heap_landed :
  schedule_rewrite_unboxed_result_sound_heap_landed_statement.
Proof.
  exact (unboxed_result_heap_gen false false _ TP.landed_fixes_sound).
Qed.

Theorem schedule_rewrite_unaliased_unboxed_result_sound_heap :
  schedule_rewrite_unaliased_unboxed_result_sound_heap_statement.
Proof. exact (unboxed_result_heap_gen false true _ TP.all_fixes_sound). Qed.

Theorem schedule_unaliased_unboxed_result_sound_heap_landed :
  schedule_unaliased_unboxed_result_sound_heap_landed_statement.
Proof. exact (unboxed_result_heap_gen false true _ TP.landed_fixes_sound). Qed.

Theorem schedule_rewrite_unboxed_result_sound_heap_local :
  schedule_rewrite_unboxed_result_sound_heap_local_statement.
Proof. exact (unboxed_result_heap_gen true false _ TP.all_fixes_sound). Qed.

Theorem schedule_unboxed_result_sound_heap_local_landed :
  schedule_unboxed_result_sound_heap_local_landed_statement.
Proof. exact (unboxed_result_heap_gen true false _ TP.landed_fixes_sound). Qed.

Theorem schedule_unaliased_unboxed_result_sound_heap_local :
  schedule_unaliased_unboxed_result_sound_heap_local_statement.
Proof. exact (unboxed_result_heap_gen true true _ TP.all_fixes_sound). Qed.

Theorem schedule_unaliased_unboxed_result_heap_local_landed :
  schedule_unaliased_unboxed_result_heap_local_landed_statement.
Proof. exact (unboxed_result_heap_gen true true _ TP.landed_fixes_sound). Qed.

Lemma changed_traversal_heap_gen (fx : fixes) :
  schedule_changed_type_sound_slots_with fx ->
  schedule_rewrite_changed_sound_traversal_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc
    Huses Hunst Hone Ht Hcis Hrv Hat Hch Hsat.
  destruct (TT.traversal_props_heap u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (changed_slots_heap_gen fx Hnh is_local (traverse_unit Auto u e) T
           sets dominated to_unbox tcr e tenv canon statics statics'
           valuation valuation' β fuel m t n v v_mid v' Hsched Hlocal Hsets
           Hkinds Hmut Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
           Hunst
           (TTS.schedule_reprs_of_sets_derived
              is_local _ T dominated to_unbox tcr e
              Hsched Hfs Hmut Hdomc Hone)
           Ht Hcis Hrv Hat Hch Hsat).
Qed.

Lemma changed_unaliased_heap_gen (fx : fixes) :
  schedule_changed_type_sound_slots_with fx ->
  schedule_changed_sound_traversal_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hunst Hu Ht Hcis Hrv Hat Hch Hsat.
  destruct (TT.traversal_props_heap u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (changed_traversal_heap_gen fx Hnh is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' β
           fuel m t n v v_mid v' Hfrag Hwfu Honce Hsched Hlocal Hsets
           (TT.block_fields_of_one_kind_traversal Auto u e) Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses Hunst
           (TTS.schedule_changed_closures_one_allocation_unaliased
              is_local _ T tcr
              Hsched Hfs Hmut Hu)
           Ht Hcis Hrv Hat Hch Hsat).
Qed.

Lemma changed_full_heap_gen (fx : fixes) :
  schedule_changed_type_sound_slots_with fx ->
  schedule_changed_sound_full_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hunst Ht Hcis Hrv Hat Hch Hsat.
  exact (changed_unaliased_heap_gen fx Hnh is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' β
           fuel m t n v v_mid v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv
           Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Hunst
           (TU.closures_unaliased_traversal_heap u e Hfrag Hwfu Honce)
           Ht Hcis Hrv Hat Hch Hsat).
Qed.

Theorem schedule_rewrite_changed_sound_traversal_heap :
  schedule_rewrite_changed_sound_traversal_heap_statement.
Proof.
  exact (changed_traversal_heap_gen _ TSC.schedule_changed_type_sound_slots).
Qed.

Theorem schedule_rewrite_changed_sound_traversal_heap_landed :
  schedule_rewrite_changed_sound_traversal_heap_landed_statement.
Proof.
  exact (changed_traversal_heap_gen _
           TSC.schedule_changed_type_sound_slots_landed).
Qed.

Theorem schedule_changed_sound_traversal_heap :
  schedule_changed_sound_traversal_heap_statement.
Proof.
  exact (changed_unaliased_heap_gen _ TSC.schedule_changed_type_sound_slots).
Qed.

Theorem schedule_changed_sound_traversal_heap_landed :
  schedule_changed_sound_traversal_heap_landed_statement.
Proof.
  exact (changed_unaliased_heap_gen _
           TSC.schedule_changed_type_sound_slots_landed).
Qed.

Theorem schedule_changed_sound_full_heap :
  schedule_changed_sound_full_heap_statement.
Proof.
  exact (changed_full_heap_gen _ TSC.schedule_changed_type_sound_slots).
Qed.

Theorem schedule_changed_sound_full_heap_landed :
  schedule_changed_sound_full_heap_landed_statement.
Proof.
  exact (changed_full_heap_gen _ TSC.schedule_changed_type_sound_slots_landed).
Qed.

(* ======================================================================== *)
(* Closures that change, wherever they are held                            *)

Lemma stored_slots_heap_gen (fx : fixes) :
  schedule_stored_type_sound_slots_with fx ->
  schedule_rewrite_stored_sound_slots_heap_with fx.
Proof.
  intros Hnh is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hsched Hlocal Hsets
    Hkinds Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht
    Hrv Hat Hsat.
  apply (proj1 (THP.type_satisfied_erase statics' valuation' v' _)).
  exact (Hnh is_local F T sets dominated to_unbox tcr e tenv canon
           (erase_statics statics) (erase_statics statics')
           (erase_env valuation) (erase_env valuation') fuel m t n (er v)
           (er v') Hsched Hlocal Hsets Hkinds Hmut
           (THP.typing_env_satisfied_strictly_erase _ _ _ Henv)
           (THP.env_in_fragment_erase _ _ _ Hfrag)
           (THP.statics_allocated_erase _ _ Halloc)
           (THH.statics_changed_heap_erase _ _ _ _ _ _ Hst)
           (THH.static_sets_whole_unchanged_erase _ _ _ _ Hwhole)
           (THP.copies_valued_erase _ _ _ _ Hcopies) Hdomc Huses Hreprs
           (THP.type_in_fragment_erase _ _ _ Ht)
           (THH.rebuilt_changed_heap_erase _ _ _ _ _ _ _ Hrv) Hat
           (proj2 (THP.type_satisfied_erase _ _ _ _) Hsat)).
Qed.

Theorem schedule_rewrite_stored_sound_slots_heap :
  schedule_rewrite_stored_sound_slots_heap_statement.
Proof.
  exact (stored_slots_heap_gen _ TSC.schedule_stored_type_sound_slots).
Qed.

Theorem schedule_rewrite_stored_sound_slots_heap_landed :
  schedule_rewrite_stored_sound_slots_heap_landed_statement.
Proof.
  exact (stored_slots_heap_gen _ TSC.schedule_stored_type_sound_slots_landed).
Qed.

Lemma stored_traversal_heap_gen (fx : fixes) :
  schedule_stored_type_sound_slots_with fx ->
  schedule_rewrite_stored_sound_traversal_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hone Ht Hrv Hat Hsat.
  destruct (TT.traversal_props_heap u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (stored_slots_heap_gen fx Hnh is_local (traverse_unit Auto u e) T
           sets dominated to_unbox tcr e tenv canon statics statics'
           valuation valuation' β fuel m t n v v' Hsched Hlocal Hsets Hkinds
           Hmut Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
           (TTS.schedule_reprs_of_sets_derived
              is_local _ T dominated to_unbox tcr e
              Hsched Hfs Hmut Hdomc Hone)
           Ht Hrv Hat Hsat).
Qed.

Lemma stored_unaliased_heap_gen (fx : fixes) :
  schedule_stored_type_sound_slots_with fx ->
  schedule_stored_sound_traversal_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Hu Ht Hrv
    Hat Hsat.
  destruct (TT.traversal_props_heap u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (stored_traversal_heap_gen fx Hnh is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' β
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets
           (TT.block_fields_of_one_kind_traversal Auto u e) Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TTS.schedule_changed_closures_one_allocation_unaliased
              is_local _ T tcr
              Hsched Hfs Hmut Hu)
           Ht Hrv Hat Hsat).
Qed.

Lemma stored_full_heap_gen (fx : fixes) :
  schedule_stored_type_sound_slots_with fx ->
  schedule_stored_sound_full_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Ht Hrv Hat
    Hsat.
  exact (stored_unaliased_heap_gen fx Hnh is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' β
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TU.closures_unaliased_traversal_heap u e Hfrag Hwfu Honce)
           Ht Hrv Hat Hsat).
Qed.

Theorem schedule_rewrite_stored_sound_traversal_heap :
  schedule_rewrite_stored_sound_traversal_heap_statement.
Proof.
  exact (stored_traversal_heap_gen _ TSC.schedule_stored_type_sound_slots).
Qed.

Theorem schedule_rewrite_stored_sound_traversal_heap_landed :
  schedule_rewrite_stored_sound_traversal_heap_landed_statement.
Proof.
  exact (stored_traversal_heap_gen _
           TSC.schedule_stored_type_sound_slots_landed).
Qed.

Theorem schedule_stored_sound_traversal_heap :
  schedule_stored_sound_traversal_heap_statement.
Proof.
  exact (stored_unaliased_heap_gen _ TSC.schedule_stored_type_sound_slots).
Qed.

Theorem schedule_stored_sound_traversal_heap_landed :
  schedule_stored_sound_traversal_heap_landed_statement.
Proof.
  exact (stored_unaliased_heap_gen _
           TSC.schedule_stored_type_sound_slots_landed).
Qed.

Theorem schedule_stored_sound_full_heap :
  schedule_stored_sound_full_heap_statement.
Proof.
  exact (stored_full_heap_gen _ TSC.schedule_stored_type_sound_slots).
Qed.

Theorem schedule_stored_sound_full_heap_landed :
  schedule_stored_sound_full_heap_landed_statement.
Proof.
  exact (stored_full_heap_gen _ TSC.schedule_stored_type_sound_slots_landed).
Qed.

(* ======================================================================== *)
(* Static sets whose representation changes, with the heap                 *)

Lemma static_slots_heap_gen (fx : fixes) :
  schedule_static_type_sound_slots_with fx ->
  schedule_rewrite_static_sound_slots_heap_with fx.
Proof.
  intros Hnh is_local F T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hsched Hlocal Hsets
    Hkinds Hmut Henv Hfrag Halloc Hst Hwhole Hcopies Hdomc Huses Hreprs Ht
    Hrv Hat Hsat.
  apply (proj1 (THP.type_satisfied_erase statics' valuation' v' _)).
  exact (Hnh is_local F T sets dominated to_unbox tcr e tenv canon
           (erase_statics statics) (erase_statics statics')
           (erase_env valuation) (erase_env valuation') fuel m t n (er v)
           (er v') Hsched Hlocal Hsets Hkinds Hmut
           (THP.typing_env_satisfied_strictly_erase _ _ _ Henv)
           (THP.env_in_fragment_erase _ _ _ Hfrag)
           (THP.statics_allocated_erase _ _ Halloc)
           (THH.statics_static_heap_erase _ _ _ _ _ _ Hst)
           (THH.static_sets_whole_unchanged_erase _ _ _ _ Hwhole)
           (THP.copies_valued_erase _ _ _ _ Hcopies) Hdomc Huses Hreprs
           (THP.type_in_fragment_erase _ _ _ Ht)
           (THH.rebuilt_static_changed_heap_erase _ _ _ _ _ _ _ Hrv) Hat
           (proj2 (THP.type_satisfied_erase _ _ _ _) Hsat)).
Qed.

Theorem schedule_rewrite_static_sound_slots_heap :
  schedule_rewrite_static_sound_slots_heap_statement.
Proof.
  exact (static_slots_heap_gen _ TSC.schedule_static_type_sound_slots).
Qed.

Theorem schedule_rewrite_static_sound_slots_heap_landed :
  schedule_rewrite_static_sound_slots_heap_landed_statement.
Proof.
  exact (static_slots_heap_gen _ TSC.schedule_static_type_sound_slots_landed).
Qed.

Lemma static_traversal_heap_gen (fx : fixes) :
  schedule_static_type_sound_slots_with fx ->
  schedule_rewrite_static_sound_traversal_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hone Ht Hrv Hat Hsat.
  destruct (TT.traversal_props_heap u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (static_slots_heap_gen fx Hnh is_local (traverse_unit Auto u e) T
           sets dominated to_unbox tcr e tenv canon statics statics'
           valuation valuation' β fuel m t n v v' Hsched Hlocal Hsets Hkinds
           Hmut Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
           (TTS.schedule_reprs_of_sets_derived
              is_local _ T dominated to_unbox tcr e
              Hsched Hfs Hmut Hdomc Hone)
           Ht Hrv Hat Hsat).
Qed.

Lemma static_unaliased_heap_gen (fx : fixes) :
  schedule_static_type_sound_slots_with fx ->
  schedule_static_sound_traversal_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Hu Ht Hrv
    Hat Hsat.
  destruct (TT.traversal_props_heap u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (static_traversal_heap_gen fx Hnh is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' β
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets
           (TT.block_fields_of_one_kind_traversal Auto u e) Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TTS.schedule_changed_closures_one_allocation_unaliased
              is_local _ T tcr
              Hsched Hfs Hmut Hu)
           Ht Hrv Hat Hsat).
Qed.

Lemma static_full_heap_gen (fx : fixes) :
  schedule_static_type_sound_slots_with fx ->
  schedule_static_sound_full_heap_with fx.
Proof.
  intros Hnh is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' β fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Ht Hrv Hat
    Hsat.
  exact (static_unaliased_heap_gen fx Hnh is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation' β
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TU.closures_unaliased_traversal_heap u e Hfrag Hwfu Honce)
           Ht Hrv Hat Hsat).
Qed.

Theorem schedule_rewrite_static_sound_traversal_heap :
  schedule_rewrite_static_sound_traversal_heap_statement.
Proof.
  exact (static_traversal_heap_gen _ TSC.schedule_static_type_sound_slots).
Qed.

Theorem schedule_rewrite_static_sound_traversal_heap_landed :
  schedule_rewrite_static_sound_traversal_heap_landed_statement.
Proof.
  exact (static_traversal_heap_gen _
           TSC.schedule_static_type_sound_slots_landed).
Qed.

Theorem schedule_static_sound_traversal_heap :
  schedule_static_sound_traversal_heap_statement.
Proof.
  exact (static_unaliased_heap_gen _ TSC.schedule_static_type_sound_slots).
Qed.

Theorem schedule_static_sound_traversal_heap_landed :
  schedule_static_sound_traversal_heap_landed_statement.
Proof.
  exact (static_unaliased_heap_gen _
           TSC.schedule_static_type_sound_slots_landed).
Qed.

Theorem schedule_static_sound_full_heap :
  schedule_static_sound_full_heap_statement.
Proof.
  exact (static_full_heap_gen _ TSC.schedule_static_type_sound_slots).
Qed.

Theorem schedule_static_sound_full_heap_landed :
  schedule_static_sound_full_heap_landed_statement.
Proof.
  exact (static_full_heap_gen _ TSC.schedule_static_type_sound_slots_landed).
Qed.

Lemma sched_unbox_types_gen (local loose : bool) (fx : fixes) :
  TP.fixes_sound fx -> schedule_unbox_types_end_to_end_heap_with local loose fx.
Proof.
  intros Hfx flag is_local u e T cannot_change code_deps dominated to_unbox
    b sets tenv canon valuation valuation' n s k vs hp rd sym allocated
    Hlocal Hsched Hfrag Hdc Hrk Hwf Hexits Honce Hvals Hsets Hunbox Hreads
    Hrun Hstep Henv Hfr Hcopies Hl.
  assert (Hcl : check_closed is_local (traverse_unit flag u e) T = true).
  { destruct local; cbn iota in Hsched.
    - exact (proj1 (SL.schedule_local_checks is_local _ T Hsched)).
    - exact (proj2 (proj1 Hsched)). }
  assert (Hplain :
    ∃ (m : nat) (t : state) (vs' : list value) (hp' : heap)
      (rd' : read_record),
      run m
        (State
           (rebuild_unit_from_tables (traverse_unit flag u e) T b e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp' rd'
      ∧ FlambdaReaperRebuildSpec.exits_observed_equal vs hp vs' hp'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym)).
  { destruct local, loose; cbn iota in Hsched.
    - exact (THS.sched_unaliased_types_end_to_end_term_heap_local_gen
               fx Hfx flag
               is_local u e T b sets tenv canon valuation valuation' n s k
               vs hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched
               Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl).
    - exact (THS.sched_types_end_to_end_term_heap_local_gen
               fx Hfx flag is_local u
               e T b sets tenv canon valuation valuation' n s k vs hp rd sym
               allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals
               Hsets Hrun Hstep Henv Hfr Hcopies Hl).
    - destruct Hsched as [Hsched Hslots].
      exact (THS.sched_unaliased_types_end_to_end_term_heap_gen fx Hfx flag
               is_local u e T b sets tenv canon valuation valuation' n s k
               vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits
               Hsched Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl).
    - destruct Hsched as [Hsched Hslots].
      exact (THS.sched_types_end_to_end_term_heap_gen
               fx Hfx flag is_local u e T b
               sets tenv canon valuation valuation' n s k vs hp rd sym
               allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched Honce
               Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl). }
  destruct Hplain as (m & t & vs' & hp' & rd' & Hm & Ht & Hobs & Hsat).
  destruct (THX.unbox_exit_heap flag is_local u e T cannot_change code_deps
              dominated to_unbox b m t k vs' hp' rd' Hlocal Hfrag Hcl Hunbox
              Hreads Hm Ht)
    as (m2 & t2 & rd2 & Hm2 & Ht2 & Hst2).
  exists m2, t2, vs', hp', rd2.
  split; [ exact Hm2 | split; [ exact Ht2 | split; [ exact Hobs | ] ] ].
  rewrite Hst2. exact Hsat.
Qed.

Theorem schedule_unbox_types_end_to_end_heap :
  schedule_unbox_types_end_to_end_heap_statement.
Proof. exact (sched_unbox_types_gen false false _ TP.all_fixes_sound). Qed.

Theorem schedule_unbox_types_end_to_end_heap_landed :
  schedule_unbox_types_end_to_end_heap_landed_statement.
Proof. exact (sched_unbox_types_gen false false _ TP.landed_fixes_sound). Qed.

Theorem schedule_unaliased_unbox_types_end_to_end_heap :
  schedule_unaliased_unbox_types_end_to_end_heap_statement.
Proof. exact (sched_unbox_types_gen false true _ TP.all_fixes_sound). Qed.

Theorem schedule_unaliased_unbox_end_to_end_heap_landed :
  schedule_unaliased_unbox_end_to_end_heap_landed_statement.
Proof. exact (sched_unbox_types_gen false true _ TP.landed_fixes_sound). Qed.

Theorem schedule_unbox_types_end_to_end_heap_local :
  schedule_unbox_types_end_to_end_heap_local_statement.
Proof. exact (sched_unbox_types_gen true false _ TP.all_fixes_sound). Qed.

Theorem schedule_unbox_types_end_to_end_heap_local_landed :
  schedule_unbox_types_end_to_end_heap_local_landed_statement.
Proof. exact (sched_unbox_types_gen true false _ TP.landed_fixes_sound). Qed.

Theorem schedule_unaliased_unbox_types_end_to_end_heap_local :
  schedule_unaliased_unbox_types_end_to_end_heap_local_statement.
Proof. exact (sched_unbox_types_gen true true _ TP.all_fixes_sound). Qed.

Theorem schedule_unaliased_unbox_heap_local_landed :
  schedule_unaliased_unbox_heap_local_landed_statement.
Proof. exact (sched_unbox_types_gen true true _ TP.landed_fixes_sound). Qed.

(* ======================================================================== *)
(* An example                                                               *)
(* ======================================================================== *)

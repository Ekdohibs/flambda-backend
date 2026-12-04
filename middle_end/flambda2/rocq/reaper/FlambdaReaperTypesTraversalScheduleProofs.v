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

(* The proofs of FlambdaReaperTypesTraversalScheduleSpec.v: those of
   FlambdaReaperTypesTraversalProofs.v, with the closedness of the tables
   of the schedule, the one allocation point of the closures of the unit
   in them (FlambdaReaperClosuresTablesScheduleProofs.v) and the
   statements of FlambdaReaperTypesScheduleChangedSpec.v in place of
   those of a least solution. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperTypesSpec FlambdaReaperTypesTraversalSpec
  FlambdaReaperScheduleSpec FlambdaReaperTypesTraversalScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing FlambdaReaperTypesProofs
  FlambdaReaperTypesTraversalProofs FlambdaReaperTypesScheduleChangedProofs
  FlambdaReaperClosuresTablesScheduleProofs
  FlambdaReaperTypesTraversalUnaliasedProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module U.
  Import FlambdaReaperUnboxing.
  Abbreviation cr_current := cr_current (only parsing).
  Abbreviation cr_function_slots := cr_function_slots (only parsing).
  Abbreviation cr_fields := cr_fields (only parsing).
  Abbreviation changed_representations :=
    changed_representations (only parsing).
  Abbreviation unit_changed_representations :=
    unit_changed_representations (only parsing).
End U.
Module TP.
  Import FlambdaReaperTypesProofs.
  Abbreviation node_eqb_decides := node_eqb_decides (only parsing).
  Abbreviation statics_changed_of_unstored :=
    statics_changed_of_unstored (only parsing).
  Abbreviation sets_whole_of_unstored := sets_whole_of_unstored (only parsing).
  Abbreviation rebuilt_changed_of_runs :=
    rebuilt_changed_of_runs (only parsing).
End TP.
Module TTP.
  Import FlambdaReaperTypesTraversalProofs.
  Abbreviation rinv_fold := rinv_fold (only parsing).
  Abbreviation sfs_iff := sfs_iff (only parsing).
  Abbreviation traversal_props := traversal_props (only parsing).
  Abbreviation block_fields_of_one_kind_traversal :=
    block_fields_of_one_kind_traversal (only parsing).
End TTP.
Module TSC.
  Import FlambdaReaperTypesScheduleChangedProofs.
  Abbreviation schedule_stored_type_sound_slots :=
    schedule_stored_type_sound_slots (only parsing).
  Abbreviation schedule_stored_type_sound_slots_landed :=
    schedule_stored_type_sound_slots_landed (only parsing).
  Abbreviation schedule_static_type_sound_slots :=
    schedule_static_type_sound_slots (only parsing).
  Abbreviation schedule_static_type_sound_slots_landed :=
    schedule_static_type_sound_slots_landed (only parsing).
End TSC.
Module CTS.
  Import FlambdaReaperClosuresTablesScheduleProofs.
  Abbreviation sched_one_allocation_unaliased :=
    sched_one_allocation_unaliased (only parsing).
End CTS.
Module TUP.
  Import FlambdaReaperTypesTraversalUnaliasedProofs.
  Abbreviation closures_unaliased_traversal :=
    closures_unaliased_traversal (only parsing).
End TUP.

(* The tables of the schedule are closed. *)
Lemma sched_closed (is_local : field -> bool) (F : facts) (T : tables) :
  schedule_solution is_local F T ->
  closed is_local (graph_of_facts F) (solution_of_tables T).
Proof.
  intros [_ Hcl]. exact (check_closed_sound is_local F T Hcl).
Qed.

(* ======================================================================== *)
(* The representations and the one allocation point                         *)
(* ======================================================================== *)

Theorem schedule_reprs_of_sets_derived :
  schedule_reprs_of_sets_derived_statement.
Proof.
  intros is_local F T dominated to_unbox tcr e Hsched Hsets Hmut Hdom Hone.
  assert (Hc : closed is_local (graph_of_facts F) (solution_of_tables T))
    by exact (sched_closed is_local F T Hsched).
  unfold U.unit_changed_representations.
  match goal with
  | |- context [U.changed_representations _ _ ?cm _ _ _ _ ?n] =>
    destruct (TTP.rinv_fold is_local F T cm dominated to_unbox tcr Hc Hsets Hmut
                Hdom Hone n)
      as (seen & Hinv1 & Hinv2)
  end.
  set (reprs := fst _) in *.
  split.
  - intros a b g Hab.
    destruct (Keyed.lookup node_eqb a reprs) as [r | ] eqn:Ha.
    + destruct (Hinv1 a r g b Hab Ha) as (x & _ & Hcur & Hmap & Hall).
      pose proof (proj1 (TTP.sfs_iff F Hsets x a _) Hcur) as Hxa.
      pose proof (proj2 ((proj2 (proj2 Hsets)) x a b _ g Hxa) Hab) as Hxb.
      pose proof (proj2 (TTP.sfs_iff F Hsets x b g) Hxb) as Hgb.
      destruct (Hall g b Hgb) as [Hb _].
      rewrite Hb. cbn [U.cr_fields U.cr_function_slots U.cr_current].
      split; [ reflexivity | split; [ reflexivity | ] ].
      split; [ reflexivity | ].
      assert (Hg : g ∈ map fst (U.cr_function_slots r)).
      { rewrite Hmap. apply in_map_iff. exists (g, b).
        split; [ reflexivity | exact Hgb ]. }
      rewrite is_bound_among. apply among_In. exact Hg.
    + destruct (Keyed.lookup node_eqb b reprs) as [r' | ] eqn:Hb;
        [ | exact I ].
      destruct (Hmut a b g Hab) as (g0 & Hba).
      destruct (Hinv1 b r' g0 a Hba Hb) as (x & _ & Hcur & _ & Hall).
      pose proof (proj1 (TTP.sfs_iff F Hsets x b _) Hcur) as Hxb.
      pose proof (proj2 ((proj2 (proj2 Hsets)) x b a _ g0 Hxb) Hba) as Hxa.
      destruct (Hall g0 a (proj2 (TTP.sfs_iff F Hsets x a g0) Hxa)) as [Ha' _].
      rewrite Ha in Ha'. discriminate Ha'.
  - intros a r Hlk.
    apply (keyed_lookup_in node_eqb TP.node_eqb_decides) in Hlk.
    exact (Hinv2 (a, r) Hlk).
Qed.

Theorem schedule_changed_closures_one_allocation_unaliased :
  schedule_changed_closures_one_allocation_unaliased_statement.
Proof.
  intros is_local F T tcr Hsched Hsets Hmut Hu.
  exact (CTS.sched_one_allocation_unaliased is_local F T tcr Hsched Hsets
           Hmut Hu).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)


(* For every value, wherever the closures that change are held. *)
Theorem schedule_rewrite_stored_type_sound_traversal :
  schedule_rewrite_stored_type_sound_traversal_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hone Ht Hrv Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  apply (TSC.schedule_stored_type_sound_slots is_local (traverse_unit Auto u e)
           T sets dominated to_unbox tcr e tenv canon statics statics'
           valuation valuation' fuel m t n v v');
    try assumption.
  exact (schedule_reprs_of_sets_derived
           is_local _ T dominated to_unbox tcr e Hsched
           Hfs Hmut Hdomc Hone).
Qed.

Theorem schedule_rewrite_stored_type_sound_traversal_landed :
  schedule_rewrite_stored_type_sound_traversal_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hone Ht Hrv Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  apply (TSC.schedule_stored_type_sound_slots_landed is_local
           (traverse_unit Auto u e) T sets dominated to_unbox tcr e tenv canon
           statics statics' valuation valuation' fuel m t n v v');
    try assumption.
  exact (schedule_reprs_of_sets_derived
           is_local _ T dominated to_unbox tcr e Hsched
           Hfs Hmut Hdomc Hone).
Qed.

Theorem schedule_stored_type_sound_traversal :
  schedule_stored_type_sound_traversal_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Hu Ht Hrv
    Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (schedule_rewrite_stored_type_sound_traversal
           is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets
           (TTP.block_fields_of_one_kind_traversal Auto u e) Henv Hfragt Halloc
           Hst Hwhole Hcopies Hdomc Huses
           (schedule_changed_closures_one_allocation_unaliased
              is_local _ T tcr Hsched
              Hfs Hmut Hu)
           Ht Hrv Hat Hsat).
Qed.

Theorem schedule_stored_type_sound_traversal_landed :
  schedule_stored_type_sound_traversal_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Hu Ht Hrv
    Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (schedule_rewrite_stored_type_sound_traversal_landed
           is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets
           (TTP.block_fields_of_one_kind_traversal Auto u e) Henv Hfragt Halloc
           Hst Hwhole Hcopies Hdomc Huses
           (schedule_changed_closures_one_allocation_unaliased
              is_local _ T tcr Hsched
              Hfs Hmut Hu)
           Ht Hrv Hat Hsat).
Qed.

(* The static sets whose representation changes included. *)
Theorem schedule_rewrite_static_type_sound_traversal :
  schedule_rewrite_static_type_sound_traversal_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hone Ht Hrv Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  apply (TSC.schedule_static_type_sound_slots is_local (traverse_unit Auto u e)
           T sets dominated to_unbox tcr e tenv canon statics statics'
           valuation valuation' fuel m t n v v');
    try assumption.
  exact (schedule_reprs_of_sets_derived
           is_local _ T dominated to_unbox tcr e Hsched
           Hfs Hmut Hdomc Hone).
Qed.

Theorem schedule_rewrite_static_type_sound_traversal_landed :
  schedule_rewrite_static_type_sound_traversal_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hone Ht Hrv Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  apply (TSC.schedule_static_type_sound_slots_landed is_local
           (traverse_unit Auto u e) T sets dominated to_unbox tcr e tenv canon
           statics statics' valuation valuation' fuel m t n v v');
    try assumption.
  exact (schedule_reprs_of_sets_derived
           is_local _ T dominated to_unbox tcr e Hsched
           Hfs Hmut Hdomc Hone).
Qed.

Theorem schedule_static_type_sound_traversal :
  schedule_static_type_sound_traversal_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Hu Ht Hrv
    Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (schedule_rewrite_static_type_sound_traversal
           is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets
           (TTP.block_fields_of_one_kind_traversal Auto u e) Henv Hfragt Halloc
           Hst Hwhole Hcopies Hdomc Huses
           (schedule_changed_closures_one_allocation_unaliased
              is_local _ T tcr Hsched
              Hfs Hmut Hu)
           Ht Hrv Hat Hsat).
Qed.

Theorem schedule_static_type_sound_traversal_landed :
  schedule_static_type_sound_traversal_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Hu Ht Hrv
    Hat Hsat.
  destruct (TTP.traversal_props u e Hfrag Hwfu Honce) as [Hmut Hfs].
  exact (schedule_rewrite_static_type_sound_traversal_landed
           is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets
           (TTP.block_fields_of_one_kind_traversal Auto u e) Henv Hfragt Halloc
           Hst Hwhole Hcopies Hdomc Huses
           (schedule_changed_closures_one_allocation_unaliased
              is_local _ T tcr Hsched
              Hfs Hmut Hu)
           Ht Hrv Hat Hsat).
Qed.

(* The statements with [changed_unstored], as corollaries. *)
Theorem schedule_rewrite_changed_type_sound_traversal :
  schedule_rewrite_changed_type_sound_traversal_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc
    Huses Hunst Hone Ht Hcis Hrv Hat Hch Hsat.
  pose proof (sched_closed is_local _ T Hsched) as Hc.
  exact (schedule_rewrite_stored_type_sound_traversal
           is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Hkinds Henv
           Hfragt Halloc (TP.statics_changed_of_unstored _ T _ Hunst _ _ Hst)
           (TP.sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hone
           Ht
           (TP.rebuilt_changed_of_runs is_local _ T _ Hc Hunst statics n v
              v_mid v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_rewrite_changed_type_sound_traversal_landed :
  schedule_rewrite_changed_type_sound_traversal_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Hkinds Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc
    Huses Hunst Hone Ht Hcis Hrv Hat Hch Hsat.
  pose proof (sched_closed is_local _ T Hsched) as Hc.
  exact (schedule_rewrite_stored_type_sound_traversal_landed
           is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Hkinds Henv
           Hfragt Halloc (TP.statics_changed_of_unstored _ T _ Hunst _ _ Hst)
           (TP.sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hone
           Ht
           (TP.rebuilt_changed_of_runs is_local _ T _ Hc Hunst statics n v
              v_mid v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_changed_type_sound_traversal :
  schedule_changed_type_sound_traversal_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hunst Hu Ht Hcis Hrv Hat Hch Hsat.
  pose proof (sched_closed is_local _ T Hsched) as Hc.
  exact (schedule_stored_type_sound_traversal
           is_local u T sets dominated to_unbox tcr e
           tenv canon statics statics' valuation valuation' fuel m t n v v'
           Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt Halloc
           (TP.statics_changed_of_unstored _ T _ Hunst _ _ Hst)
           (TP.sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hu
           Ht
           (TP.rebuilt_changed_of_runs is_local _ T _ Hc Hunst statics n v
              v_mid v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_changed_type_sound_traversal_landed :
  schedule_changed_type_sound_traversal_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hunst Hu Ht Hcis Hrv Hat Hch Hsat.
  pose proof (sched_closed is_local _ T Hsched) as Hc.
  exact (schedule_stored_type_sound_traversal_landed is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v'
           Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt Halloc
           (TP.statics_changed_of_unstored _ T _ Hunst _ _ Hst)
           (TP.sets_whole_of_unstored T _ _ _ Hwhole) Hcopies Hdomc Huses Hu
           Ht
           (TP.rebuilt_changed_of_runs is_local _ T _ Hc Hunst statics n v
              v_mid v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_stored_type_sound_full :
  schedule_stored_type_sound_full_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Ht Hrv Hat
    Hsat.
  exact (schedule_stored_type_sound_traversal is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TUP.closures_unaliased_traversal u e Hfrag Hwfu Honce)
           Ht Hrv Hat Hsat).
Qed.

Theorem schedule_stored_type_sound_full_landed :
  schedule_stored_type_sound_full_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Ht Hrv Hat
    Hsat.
  exact (schedule_stored_type_sound_traversal_landed is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TUP.closures_unaliased_traversal u e Hfrag Hwfu Honce)
           Ht Hrv Hat Hsat).
Qed.

(* The static sets whose representation changes included. *)
Theorem schedule_static_type_sound_full :
  schedule_static_type_sound_full_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Ht Hrv Hat
    Hsat.
  exact (schedule_static_type_sound_traversal is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TUP.closures_unaliased_traversal u e Hfrag Hwfu Honce)
           Ht Hrv Hat Hsat).
Qed.

Theorem schedule_static_type_sound_full_landed :
  schedule_static_type_sound_full_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v' Hfrag Hwfu Honce Hsched
    Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses Ht Hrv Hat
    Hsat.
  exact (schedule_static_type_sound_traversal_landed is_local u T sets dominated
           to_unbox tcr e tenv canon statics statics' valuation valuation'
           fuel m t n v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt
           Halloc Hst Hwhole Hcopies Hdomc Huses
           (TUP.closures_unaliased_traversal u e Hfrag Hwfu Honce)
           Ht Hrv Hat Hsat).
Qed.

(* The statements with [changed_unstored], as corollaries. *)
Theorem schedule_changed_type_sound_full :
  schedule_changed_type_sound_full_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hunst Ht Hcis Hrv Hat Hch Hsat.
  pose proof (sched_closed is_local _ T Hsched) as Hc.
  exact (schedule_stored_type_sound_full
           is_local u T sets dominated to_unbox tcr e tenv
           canon statics statics' valuation valuation' fuel m t n v v' Hfrag
           Hwfu Honce Hsched Hlocal Hsets Henv Hfragt Halloc
           (TP.statics_changed_of_unstored _ T _ Hunst
              _ _ Hst)
           (TP.sets_whole_of_unstored T _ _ _ Hwhole)
           Hcopies Hdomc Huses Ht
           (TP.rebuilt_changed_of_runs is_local _ T _ Hc
              Hunst statics n v v_mid v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

Theorem schedule_changed_type_sound_full_landed :
  schedule_changed_type_sound_full_landed_statement.
Proof.
  intros is_local u T sets dominated to_unbox tcr e tenv canon statics
    statics' valuation valuation' fuel m t n v v_mid v' Hfrag Hwfu Honce
    Hsched Hlocal Hsets Henv Hfragt Halloc Hst Hwhole Hcopies Hdomc Huses
    Hunst Ht Hcis Hrv Hat Hch Hsat.
  pose proof (sched_closed is_local _ T Hsched) as Hc.
  exact (schedule_stored_type_sound_full_landed
           is_local u T sets dominated to_unbox
           tcr e tenv canon statics statics' valuation valuation' fuel m t n
           v v' Hfrag Hwfu Honce Hsched Hlocal Hsets Henv Hfragt Halloc
           (TP.statics_changed_of_unstored _ T _ Hunst
              _ _ Hst)
           (TP.sets_whole_of_unstored T _ _ _ Hwhole)
           Hcopies Hdomc Huses Ht
           (TP.rebuilt_changed_of_runs is_local _ T _ Hc
              Hunst statics n v v_mid v' Hcis Hrv Hch)
           Hat Hsat).
Qed.

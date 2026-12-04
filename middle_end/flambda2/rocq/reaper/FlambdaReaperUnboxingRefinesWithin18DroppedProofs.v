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
   FlambdaReaperUnboxingRefinesWithin10Proofs.v with the lemmas of
   FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v,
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
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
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
Module W2P.
  Import FlambdaReaperUnboxingRefinesWithin2Proofs.
  Abbreviation renamed_variable := renamed_variable (only parsing).
End W2P.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation renamed_all_constants := renamed_all_constants (only parsing).
  Abbreviation in_unused := in_unused (only parsing).
  Abbreviation P_has_usage := P_has_usage (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation P_any_usage := P_any_usage (only parsing).
  Abbreviation inb_In := inb_In (only parsing).
  Abbreviation poison_argument_spec := poison_argument_spec (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation poison_constructor_spec :=
    poison_constructor_spec (only parsing).
End W3P.
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation prepare_fold_facts := prepare_fold_facts (only parsing).
End W6PP.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation aliases_of_callees := aliases_of_callees (only parsing).
  Abbreviation facts_poison_of_within := facts_poison_of_within (only parsing).
End W6P.
Module W7P.
  Import FlambdaReaperUnboxingRefinesWithin7Proofs.
  Abbreviation plain_callees_used := plain_callees_used (only parsing).
End W7P.
Module W8P.
  Import FlambdaReaperUnboxingRefinesWithin8Proofs.
  Abbreviation in_rename_alias := in_rename_alias (only parsing).
End W8P.
Module W9PP.
  Import FlambdaReaperUnboxingRefinesWithin9PoisonProofs.
  Abbreviation in_read := in_read (only parsing).
  Abbreviation asked_alias := asked_alias (only parsing).
  Abbreviation of_P0 := of_P0 (only parsing).
  Abbreviation asked_aias := asked_aias (only parsing).
End W9PP.
Module W9P.
  Import FlambdaReaperUnboxingRefinesWithin9Proofs.
  Abbreviation usages_of_read := usages_of_read (only parsing).
  Abbreviation reads_rest := reads_rest (only parsing).
  Abbreviation unused_argument_poison := unused_argument_poison (only parsing).
  Abbreviation plain_unit_reads_rest := plain_unit_reads_rest (only parsing).
  Abbreviation read_flow3_refines_cc := read_flow3_refines_cc (only parsing).
  Abbreviation read_flow3_observably_local :=
    read_flow3_observably_local (only parsing).
  Abbreviation read_flow3_refines_observably :=
    read_flow3_refines_observably (only parsing).
  Abbreviation read_never_refines_cc := read_never_refines_cc (only parsing).
  Abbreviation read_never_observably_local :=
    read_never_observably_local (only parsing).
  Abbreviation read_never_refines_observably :=
    read_never_refines_observably (only parsing).
End W9P.
Module W10R.
  Import FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
  Abbreviation plain_unit_facts_rebuilt :=
    plain_unit_facts_rebuilt (only parsing).
  Abbreviation args_kept_rebuilt := args_kept_rebuilt (only parsing).
End W10R.
Module W10Sh.
  Import FlambdaReaperUnboxingRefinesWithin10ShapeProofs.
  Abbreviation good := good (only parsing).
  Abbreviation rebuilt_good := rebuilt_good (only parsing).
  Abbreviation args_kept_callee := args_kept_callee (only parsing).
End W10Sh.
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
  Abbreviation rebuild_arguments_dropped :=
    rebuild_arguments_dropped (only parsing).
  Abbreviation sites_met_dropped := sites_met_dropped (only parsing).
  Abbreviation read_of_rest_dropped := read_of_rest_dropped (only parsing).
End W18V.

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
  pose proof (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
    as Hreads.
  pose proof (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu
                Hcc Hpr HL) as Hcal.
  destruct (W10R.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc
              (fun n => s_has_usage (solution_of_tables T) n = false)
              (fun _ => true)
              (dropped_unused (traverse_unit flag u e) (solution_of_tables T))
              (fun en ap Hd _ _ =>
                 W18V.rebuild_arguments_dropped _ _ en ap Hd)
              (unit_calls_ok_true _) Hdr Hpu Hcc Hpr (proj2 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hv & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal |- *.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r _ eq_refl
               (check_closed_sound _ _ T (proj2 HL)) Hok).
    - exact (W18V.sites_met_dropped T L1 L r HL Hok Hreads). }
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  exact (W18V.read_of_rest_dropped T L1 L r HL Hok Hreads Hfp Hal).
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
  intros Hpu Hcc Hpr Hdr HL Hcu.
  destruct (sched_plain_read_usages_dropped_gen flag u e T cannot_change pdc
              Hpu Hcc Hpr Hdr HL)
    as (r & Hok & E).
  exists r. split; [ exact Hok | ]. rewrite E. unfold read_usages_ok.
  rewrite (W3P.P_any_usage _ T Node_all_constants), Hcu. reflexivity.
Qed.

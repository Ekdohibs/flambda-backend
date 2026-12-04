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

(* The proofs of FlambdaReaperNeverReturnsScheduleLocalSpec.v: those of
   FlambdaReaperNeverReturnsScheduleProofs.v, for the stages of the
   schedule with the rule of the fix: the check of the witnesses of known
   arity is that of FlambdaReaperNeverReturnsScheduleProofs.v for the
   rules with the fix (FlambdaReaperScheduleLocalProofs
   .concludes_local_ok). Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaSemanticsSpec FlambdaSemanticsProofs
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperSolutionProofs FlambdaReaperNeverReturnsSpec
  FlambdaReaperLocalFields FlambdaReaperScheduleLocalSpec
  FlambdaReaperNeverReturnsScheduleLocalSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperCallingConventionsSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperRebuildProofs
  FlambdaReaperWrapperProofs FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesCallsProofs FlambdaReaperWrapperSpec
  FlambdaReaperWrapperAutoProofs FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesClosuresProofs FlambdaReaperScheduleLocalProofs
  FlambdaReaperNeverReturnsProofs FlambdaReaperNeverReturnsScheduleProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module SL.
  Import FlambdaReaperScheduleLocalProofs.
  Abbreviation schedule_local_apply_widgets := schedule_local_apply_widgets
    (only parsing).
  Abbreviation schedule_local_field_used_exact :=
    schedule_local_field_used_exact (only parsing).
  Abbreviation schedule_local_checks := schedule_local_checks
    (only parsing).
  Abbreviation concludes_local_ok := concludes_local_ok (only parsing).
  Abbreviation reached_local_with := reached_local_with (only parsing).
End SL.

Module WA.
  Import FlambdaReaperWrapperAutoProofs.
  Abbreviation unit_known := KnownWitnesses.unit_known (only parsing).
End WA.

Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation traverse_widgets_read_only := traverse_widgets_read_only
    (only parsing).
End LP.

Module NRS.
  Import FlambdaReaperNeverReturnsScheduleProofs.
  Abbreviation known_witnesses_s := known_witnesses_s (only parsing).
  Abbreviation sched_unit_checked := sched_unit_checked (only parsing).
  Abbreviation sched_repr_unboxing_checked := sched_repr_unboxing_checked
    (only parsing).
End NRS.

Module NRP.
  Import FlambdaReaperNeverReturnsProofs.
  Abbreviation well_formed_exn := well_formed_exn (only parsing).
  Abbreviation rebuild_unbox_fixed_local_never_returns :=
    RCP.rebuild_unbox_fixed_local_never_returns (only parsing).
  Abbreviation rebuild_unbox_fixed_refines_cc_never_returns :=
    RCP.rebuild_unbox_fixed_refines_cc_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_local_never_returns :=
    RCL.rebuild_repr_fixed_local_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_refines_cc_never_returns :=
    RCL.rebuild_repr_fixed_refines_cc_never_returns (only parsing).
End NRP.

(* ======================================================================== *)
(* [check_known_witnesses]                                                  *)
(* ======================================================================== *)

Theorem schedule_local_known_witnesses :
  schedule_local_known_witnesses_statement.
Proof.
  intros is_local u e T Hloc Hsched.
  destruct (WA.unit_known Auto u e) as [Hkf Hcons].
  pose proof (LP.traverse_widgets_read_only u e) as Hro.
  unfold unit_code_deps.
  rewrite traverse_unit_acc_facts in Hsched, Hro |- *.
  exact (NRS.known_witnesses_s concludes_local SL.concludes_local_ok _
           is_local T Hloc (SL.reached_local_with _ _ _ (proj1 Hsched)) Hkf
           Hcons Hro).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The three checks that FlambdaReaperNeverReturnsProofs reads of a least
   solution, for the tables of the schedule with the fix. *)
Lemma schedule_local_checks3 (is_local : field -> bool) (u : unit_interface)
    (e : expr) (T : tables) :
  is_local_slots_only is_local ->
  schedule_solution_local is_local (traverse_unit Auto u e) T ->
  closed is_local (graph_of_facts (traverse_unit Auto u e))
    (solution_of_tables T)
  ∧ FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true
  ∧ FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true.
Proof.
  intros Hloc Hs. split; [ | split ].
  - exact (check_closed_sound is_local _ T
             (proj1 (SL.schedule_local_checks is_local _ T Hs))).
  - exact (SL.schedule_local_apply_widgets is_local _ T Hloc Hs
             (LP.traverse_widgets_read_only u e)).
  - exact (schedule_local_known_witnesses is_local u e T Hloc Hs).
Qed.

Theorem schedule_never_returns_derived_local :
  schedule_never_returns_derived_local_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc Hloc Hfrag Hany
    Hres Hwf Hexits Hkg Hsched Hcc Hcalls Hreads.
  pose proof (NRP.well_formed_exn u e Hwf) as Hewf.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hclosed Hlrs].
  apply (NRP.rebuild_unbox_fixed_local_never_returns
           Auto is_local u e T cannot_change dominated to_unbox pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  - exact (SL.schedule_local_field_used_exact is_local _ T Hsched).
  - exact (proj1 (proj2 (schedule_local_checks3 is_local u e T Hloc
                           Hsched))).
  - unfold calls_unboxing_unchecked in Hcalls. unfold calls_unboxing_nr.
    apply andb_true_iff in Hcalls as [Hcalls Huses].
    rewrite Huses, andb_true_r.
    exact (NRS.sched_unit_checked is_local u e T _ _ Hloc Hfrag Hewf Hkg
             (schedule_local_checks3 is_local u e T Hloc Hsched) Hcalls).
Qed.

Theorem schedule_repr_never_returns_derived_local :
  schedule_repr_never_returns_derived_local_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox tcr pdc Hloc Hfrag
    Hany Hres Hwf Hexits Hkg Hsched Hcc Hcalls Hreads.
  pose proof (NRP.well_formed_exn u e Hwf) as Hewf.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hclosed Hlrs].
  apply (NRP.rebuild_repr_fixed_local_never_returns
           Auto is_local u e T cannot_change dominated to_unbox tcr pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  - exact (SL.schedule_local_field_used_exact is_local _ T Hsched).
  - exact (proj1 (proj2 (schedule_local_checks3 is_local u e T Hloc
                           Hsched))).
  - exact (NRS.sched_repr_unboxing_checked is_local u e T cannot_change
             dominated to_unbox tcr Hloc Hfrag Hewf Hkg
             (schedule_local_checks3 is_local u e T Hloc Hsched) Hcalls).
Qed.

Theorem schedule_never_returns_local_cc :
  schedule_never_returns_local_cc_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc Hloc Hfrag Hewf
    Hkg Hsched Hcalls Hreads.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hclosed _].
  apply (NRP.rebuild_unbox_fixed_refines_cc_never_returns
           Auto is_local u e T cannot_change dominated to_unbox pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  unfold calls_unboxing_unchecked in Hcalls. unfold calls_unboxing_nr.
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  rewrite Huses, andb_true_r.
  exact (NRS.sched_unit_checked is_local u e T _ _ Hloc Hfrag Hewf Hkg
           (schedule_local_checks3 is_local u e T Hloc Hsched) Hcalls).
Qed.

Theorem schedule_repr_never_returns_local_cc :
  schedule_repr_never_returns_local_cc_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox tcr pdc Hloc Hfrag
    Hewf Hkg Hsched Hcalls Hreads.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hclosed _].
  apply (NRP.rebuild_repr_fixed_refines_cc_never_returns
           Auto is_local u e T cannot_change dominated to_unbox tcr pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  exact (NRS.sched_repr_unboxing_checked is_local u e T cannot_change
           dominated to_unbox tcr Hloc Hfrag Hewf Hkg
           (schedule_local_checks3 is_local u e T Hloc Hsched) Hcalls).
Qed.

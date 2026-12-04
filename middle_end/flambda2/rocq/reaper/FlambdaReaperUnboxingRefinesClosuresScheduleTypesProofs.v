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

(* The proofs of FlambdaReaperUnboxingRefinesClosuresScheduleTypesSpec.v.
   Nothing here needs review.

   Each form [_local] composes the refinement of the rebuild with types
   and changes of calling convention for the tables of the schedule
   (FlambdaReaperTypesScheduleRebuildProofs
   .schedule_cc_with_types_refines_observably_local) with the form
   [_refines_cc] of the statement ([sched_local]); each form [_observably]
   is the form [_local] under the old premise on local fields
   ([sched_observably]). The forms of [upx_read] and [upx_tables] read
   the link off the tables of the schedule on the first rebuilt unit, as
   FlambdaReaperUnboxingRefinesClosuresScheduleProofs.v does. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec FlambdaReaperLeastSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec
  FlambdaReaperUnboxingRefinesClosuresScheduleTypesSpec.
From OxCamlFlambda2 Require FlambdaReaperScheduleSpec
  FlambdaReaperFlowProofs FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperTypesScheduleRebuildProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs
  FlambdaReaperUnboxingRefinesClosuresCallsProofs
  FlambdaReaperUnboxingRefinesClosuresHeldProofs
  FlambdaReaperUnboxingRefinesClosuresHeldUsesProofs
  FlambdaReaperUnboxingRefinesClosuresLinkProofs
  FlambdaReaperUnboxingRefinesClosuresOverProofs
  FlambdaReaperUnboxingRefinesClosuresPairedProofs
  FlambdaReaperUnboxingRefinesClosuresParamsProofs
  FlambdaReaperUnboxingRefinesClosuresReachProofs
  FlambdaReaperUnboxingRefinesClosuresUnknownProofs
  FlambdaReaperUnboxingRefinesClosuresUpProofs
  FlambdaReaperUnboxingRefinesClosuresUsageTablesProofs
  FlambdaReaperUnboxingRefinesClosuresUsageUpProofs
  FlambdaReaperUnboxingRefinesClosuresWrapsProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module URP.
  Import FlambdaReaperUnboxingRefinesProofs.
  Abbreviation refines_observably_refines := refines_observably_refines
    (only parsing).
End URP.
Module TSR.
  Import FlambdaReaperTypesScheduleRebuildProofs.
  Abbreviation schedule_cc_with_types_refines_observably_local :=
    schedule_cc_with_types_refines_observably_local (only parsing).
End TSR.
Module CS.
  Import FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
  Abbreviation schedule_read_link_upx_link := schedule_read_link_upx_link
    (only parsing).
End CS.
Module RUP.
  Import FlambdaReaperUnboxingRefinesClosuresUnknownProofs.
  Abbreviation rebuild_repr_upx_link_with_types_refines_cc :=
    rebuild_repr_upx_link_with_types_refines_cc (only parsing).
End RUP.
Module PP.
  Import FlambdaReaperUnboxingRefinesClosuresPairedProofs.
  Abbreviation read_link_of_tables_resolved :=
    read_link_of_tables_resolved (only parsing).
End PP.
Module FP.
  Import FlambdaReaperFlowProofs.
  Abbreviation old_premise_local_reads_used := old_premise_local_reads_used
    (only parsing).
End FP.

(* The form [_local]: the rebuild with types and changes of calling
   convention, for the tables of the schedule, refines the unit, and the
   form [_refines_cc] [thm] the rest. *)
Ltac sched_local thm :=
  hnf; intros;
  eapply URP.refines_observably_refines;
  [ | eapply thm; eassumption ];
  eapply TSR.schedule_cc_with_types_refines_observably_local; eassumption.

(* The form [_observably]: the form [_local] [thm] under the old premise
   on local fields. *)
Ltac sched_observably thm :=
  hnf; intros; eapply thm; try eassumption;
  eapply FP.old_premise_local_reads_used; eassumption.

(* The link of round cf12 from [read_link], for the tables of the
   schedule on the first rebuilt unit. *)
Ltac link_of_read :=
  match goal with
  | Hl : FlambdaReaperScheduleSpec.schedule_solution ?is_local ?F1 ?T1,
    Hw : analysis_within_read ?is_local ?r ?F1 ?F ?T = true,
    Hc : check_closed ?is_local ?F ?T = true,
    Hlr : check_local_reads_used ?is_local ?F ?T = true,
    Hok : renaming_ok ?r ?e = true,
    Hrl : read_link ?up ?cc ?r ?F ?T ?F1 ?e = true |- _ =>
    pose proof (CS.schedule_read_link_upx_link is_local r F1 F T T1 e up cc
                  Hl Hw Hc Hlr Hok Hrl)
  end.

(* The forms with the tables of the unit in place of [read_link]. *)
Ltac read_of_tables thm :=
  hnf; intros; eapply thm; try eassumption;
  refine (PP.read_link_of_tables_resolved _ _ _ _ _ _ _ _ _ _ _ _ _ _ _);
  first
    [ eassumption
    | match goal with H : calls_live _ _ _ |- _ => exact H end ].

Module CCalls.
  Import FlambdaReaperUnboxingRefinesClosuresCallsProofs.
  Abbreviation cc := rebuild_repr_calls_with_types_refines_cc (only parsing).
End CCalls.
Module CHeld.
  Import FlambdaReaperUnboxingRefinesClosuresHeldProofs.
  Abbreviation cc := rebuild_repr_held_with_types_refines_cc (only parsing).
End CHeld.
Module CHeldUses.
  Import FlambdaReaperUnboxingRefinesClosuresHeldUsesProofs.
  Abbreviation cc := rebuild_repr_held_d_with_types_refines_cc (only parsing).
End CHeldUses.
Module CLink.
  Import FlambdaReaperUnboxingRefinesClosuresLinkProofs.
  Abbreviation cc :=
    rebuild_repr_upx_within_with_types_refines_cc (only parsing).
End CLink.
Module COver.
  Import FlambdaReaperUnboxingRefinesClosuresOverProofs.
  Abbreviation cc := rebuild_repr_over_with_types_refines_cc (only parsing).
End COver.
Module CParams.
  Import FlambdaReaperUnboxingRefinesClosuresParamsProofs.
  Abbreviation cc := rebuild_repr_params_with_types_refines_cc (only parsing).
End CParams.
Module CReach.
  Import FlambdaReaperUnboxingRefinesClosuresReachProofs.
  Abbreviation cc := rebuild_repr_reach_with_types_refines_cc (only parsing).
End CReach.
Module CUnknown.
  Import FlambdaReaperUnboxingRefinesClosuresUnknownProofs.
  Abbreviation cc := rebuild_repr_upx_link_with_types_refines_cc (only parsing).
End CUnknown.
Module CUp.
  Import FlambdaReaperUnboxingRefinesClosuresUpProofs.
  Abbreviation cc := rebuild_repr_up_with_types_refines_cc (only parsing).
End CUp.
Module CUsageTables.
  Import FlambdaReaperUnboxingRefinesClosuresUsageTablesProofs.
  Abbreviation cc :=
    rebuild_repr_usage_tables_with_types_refines_cc (only parsing).
End CUsageTables.
Module CUsageUp.
  Import FlambdaReaperUnboxingRefinesClosuresUsageUpProofs.
  Abbreviation cc :=
    rebuild_repr_usage_link_with_types_refines_cc (only parsing).
End CUsageUp.
Module CWraps.
  Import FlambdaReaperUnboxingRefinesClosuresWrapsProofs.
  Abbreviation cc := rebuild_repr_wraps_with_types_refines_cc (only parsing).
End CWraps.

Theorem schedule_repr_calls_with_types_local :
  schedule_repr_calls_with_types_local_statement.
Proof. sched_local CCalls.cc. Qed.

Theorem schedule_repr_calls_with_types_observably :
  schedule_repr_calls_with_types_observably_statement.
Proof. sched_observably schedule_repr_calls_with_types_local. Qed.

Theorem schedule_repr_held_with_types_local :
  schedule_repr_held_with_types_local_statement.
Proof. sched_local CHeld.cc. Qed.

Theorem schedule_repr_held_with_types_observably :
  schedule_repr_held_with_types_observably_statement.
Proof. sched_observably schedule_repr_held_with_types_local. Qed.

Theorem schedule_repr_held_d_with_types_local :
  schedule_repr_held_d_with_types_local_statement.
Proof. sched_local CHeldUses.cc. Qed.

Theorem schedule_repr_held_d_with_types_observably :
  schedule_repr_held_d_with_types_observably_statement.
Proof. sched_observably schedule_repr_held_d_with_types_local. Qed.

Theorem schedule_repr_upx_within_with_types_local :
  schedule_repr_upx_within_with_types_local_statement.
Proof. sched_local CLink.cc. Qed.

Theorem schedule_repr_upx_within_with_types_observably :
  schedule_repr_upx_within_with_types_observably_statement.
Proof. sched_observably schedule_repr_upx_within_with_types_local. Qed.

Theorem schedule_repr_over_with_types_local :
  schedule_repr_over_with_types_local_statement.
Proof. sched_local COver.cc. Qed.

Theorem schedule_repr_over_with_types_observably :
  schedule_repr_over_with_types_observably_statement.
Proof. sched_observably schedule_repr_over_with_types_local. Qed.

Theorem schedule_repr_params_with_types_local :
  schedule_repr_params_with_types_local_statement.
Proof. sched_local CParams.cc. Qed.

Theorem schedule_repr_params_with_types_observably :
  schedule_repr_params_with_types_observably_statement.
Proof. sched_observably schedule_repr_params_with_types_local. Qed.

Theorem schedule_repr_reach_with_types_local :
  schedule_repr_reach_with_types_local_statement.
Proof. sched_local CReach.cc. Qed.

Theorem schedule_repr_reach_with_types_observably :
  schedule_repr_reach_with_types_observably_statement.
Proof. sched_observably schedule_repr_reach_with_types_local. Qed.

Theorem schedule_repr_upx_read_with_types_refines_cc :
  schedule_repr_upx_read_with_types_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up r.
  intros. link_of_read.
  eapply (RUP.rebuild_repr_upx_link_with_types_refines_cc
            flag is_local u e T T1 cc dominated to_unbox tcr pdc nr up);
    eassumption.
Qed.

Theorem schedule_repr_upx_read_with_types_local :
  schedule_repr_upx_read_with_types_local_statement.
Proof. sched_local schedule_repr_upx_read_with_types_refines_cc. Qed.

Theorem schedule_repr_upx_read_with_types_observably :
  schedule_repr_upx_read_with_types_observably_statement.
Proof. sched_observably schedule_repr_upx_read_with_types_local. Qed.

Theorem schedule_repr_upx_tables_with_types_refines_cc :
  schedule_repr_upx_tables_with_types_refines_cc_statement.
Proof. read_of_tables schedule_repr_upx_read_with_types_refines_cc. Qed.

Theorem schedule_repr_upx_tables_with_types_local :
  schedule_repr_upx_tables_with_types_local_statement.
Proof. read_of_tables schedule_repr_upx_read_with_types_local. Qed.

Theorem schedule_repr_upx_tables_with_types_observably :
  schedule_repr_upx_tables_with_types_observably_statement.
Proof. read_of_tables schedule_repr_upx_read_with_types_observably. Qed.

Theorem schedule_repr_upx_link_with_types_local :
  schedule_repr_upx_link_with_types_local_statement.
Proof. sched_local CUnknown.cc. Qed.

Theorem schedule_repr_upx_link_with_types_observably :
  schedule_repr_upx_link_with_types_observably_statement.
Proof. sched_observably schedule_repr_upx_link_with_types_local. Qed.

Theorem schedule_repr_up_with_types_local :
  schedule_repr_up_with_types_local_statement.
Proof. sched_local CUp.cc. Qed.

Theorem schedule_repr_up_with_types_observably :
  schedule_repr_up_with_types_observably_statement.
Proof. sched_observably schedule_repr_up_with_types_local. Qed.

Theorem schedule_repr_usage_tables_with_types_local :
  schedule_repr_usage_tables_with_types_local_statement.
Proof. sched_local CUsageTables.cc. Qed.

Theorem schedule_repr_usage_tables_with_types_observably :
  schedule_repr_usage_tables_with_types_observably_statement.
Proof. sched_observably schedule_repr_usage_tables_with_types_local. Qed.

Theorem schedule_repr_usage_link_with_types_local :
  schedule_repr_usage_link_with_types_local_statement.
Proof. sched_local CUsageUp.cc. Qed.

Theorem schedule_repr_usage_link_with_types_observably :
  schedule_repr_usage_link_with_types_observably_statement.
Proof. sched_observably schedule_repr_usage_link_with_types_local. Qed.

Theorem schedule_repr_wraps_with_types_local :
  schedule_repr_wraps_with_types_local_statement.
Proof. sched_local CWraps.cc. Qed.

Theorem schedule_repr_wraps_with_types_observably :
  schedule_repr_wraps_with_types_observably_statement.
Proof. sched_observably schedule_repr_wraps_with_types_local. Qed.

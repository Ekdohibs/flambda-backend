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
   FlambdaReaperUnboxingRefinesWithin17RetProofs.v, with
   [sites_met_from] for the tables of the schedule
   (FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v) and the tables of
   the schedule closed. *)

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
Module W17P.
  Import FlambdaReaperUnboxingRefinesWithin17Proofs.
  Abbreviation ret_tables_flow3_wk := ret_tables_flow3_wk (only parsing).
  Abbreviation ret_tables_never_wk := ret_tables_never_wk (only parsing).
  Abbreviation well_formed_code_closed :=
    well_formed_code_closed (only parsing).
End W17P.
Module W18V.
  Import FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
  Abbreviation sites_met_from := sites_met_from (only parsing).
End W18V.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem sched_cc_trailing_analysis_within :
  sched_cc_trailing_analysis_within_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Htc Hco Hpr HL Hup.
  destruct (cc_unit_facts flag (fun _ => false) u e T cannot_change pdc
              (fun _ => False)
              (trailing_call_ok (traverse_unit flag u e)
                 (solution_of_tables T) (fun n => mem_node n cannot_change)
                 (unit_code_deps flag u e) (static_names code_ids_bound e)
                 (bound_code_metadata e))
              (fun en ap Hn Hok =>
                 eq_ind_r
                   (fun l => Forall2 (arg_le (fun _ => False)) l (ap_args ap))
                   (forall2_arg_le_refl (fun _ => False) (ap_args ap))
                   (rebuild_arguments_kept _ _ en ap
                      (trailing_call_kept _ _ _ _ _ _ ap Hn Hok)))
              (fun en ap pds rds Hch Hok =>
                 trailing_call_changed _ _ _ _ _ _ en ap pds rds Hch Hok)
              Hco Hpu
              (trailing_code_kept _ _ _ _ e Htc) Hpr (proj2 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1. rewrite HF in HL, Hup |- *.
  apply (FlambdaReaperUnboxingRefinesWithin4Proofs.within_poison_analysis_within
           (fun _ => false) r (facts_of_list L1) (facts_of_list L) T Hup).
  - exact (facts_within_eq (fun _ => false) T _ L1 L r (fun _ => False)
             eq_refl
             (FlambdaReaperSolutionProofs.check_closed_sound _ _ T (proj2 HL))
             Hok).
  - exact (W18V.sites_met_from T L1 L r HL Hok).
Qed.

Theorem sched_cc_trailing_ret_wk_observably :
  sched_cc_trailing_ret_wk_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany
    Hrk Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck
    Hwk.
  destruct (sched_cc_trailing_analysis_within flag u e T cannot_change pdc
              Hpu Htc Hco Hpr HL Hup)
    as (r & Hok & Haw).
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                (fun _ => false) u e T no_local_slots_only
                (or_introl (fun _ => eq_refl))) as Hlrs.
  destruct (FlambdaReaperUnboxingRefinesWithin3Proofs.analysis_within_closed
              (fun _ => false) r _ _ T Haw (proj2 HL) Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_flow3_wk flag (fun _ => false) u e T _ cannot_change
           dominated to_unbox pdc nr slots no_local_slots_only Hfrag
           (proj2 HL) Hfrag1 Hc1 Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin3Proofs
            .analysis_within_used_reach_covered
              (fun _ => false) r _ _ T e Hok Haw)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag (fun _ => false) u e T cannot_change pdc
              no_local_slots_only Hfrag Hany Hrk Hwf Hone (proj2 HL) Hlrs
              Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem sched_cc_trailing_never_ret_wk :
  sched_cc_trailing_never_ret_wk_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc slots Hfrag Hany
    Hrk Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck
    Hwk.
  destruct (sched_cc_trailing_analysis_within flag u e T cannot_change pdc
              Hpu Htc Hco Hpr HL Hup)
    as (r & Hok & Haw).
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                (fun _ => false) u e T no_local_slots_only
                (or_introl (fun _ => eq_refl))) as Hlrs.
  destruct (FlambdaReaperUnboxingRefinesWithin3Proofs.analysis_within_closed
              (fun _ => false) r _ _ T Haw (proj2 HL) Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_never_wk flag (fun _ => false) u e T _ cannot_change
           dominated to_unbox pdc _ slots no_local_slots_only Hfrag
           (proj2 HL) Hfrag1 Hc1 Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin3Proofs
            .analysis_within_used_reach_covered
              (fun _ => false) r _ _ T e Hok Haw)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag (fun _ => false) u e T cannot_change pdc
              no_local_slots_only Hfrag Hany Hrk Hwf Hone (proj2 HL) Hlrs
              Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem sched_ret_trailing_analysis_within :
  sched_ret_trailing_analysis_within_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Htc Hco Hpr HL Hup.
  destruct (ret_unit_facts flag (fun _ => false) u e T cannot_change pdc
              (fun _ => False)
              (ret_call_args_ok (traverse_unit flag u e)
                 (solution_of_tables T) (fun n => mem_node n cannot_change)
                 (unit_code_deps flag u e) (static_names code_ids_bound e)
                 (bound_code_metadata e))
              (fun en ap Hn Hok =>
                 eq_ind_r
                   (fun l => Forall2 (arg_le (fun _ => False)) l (ap_args ap))
                   (forall2_arg_le_refl (fun _ => False) (ap_args ap))
                   (rebuild_arguments_kept _ _ en ap
                      (ret_call_kept _ _ _ _ _ _ ap Hn Hok)))
              (fun en ap pds rds Hch Hok =>
                 ret_call_changed _ _ _ _ _ _ en ap pds rds Hch Hok)
              Hco Hpu
              (ret_code_kept _ _ _ _ e Htc) Hpr (proj2 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1. rewrite HF in HL, Hup |- *.
  apply (FlambdaReaperUnboxingRefinesWithin4Proofs.within_poison_analysis_within
           (fun _ => false) r (facts_of_list L1) (facts_of_list L) T Hup).
  - exact (facts_within_eq (fun _ => false) T _ L1 L r (fun _ => False)
             eq_refl
             (FlambdaReaperSolutionProofs.check_closed_sound _ _ T (proj2 HL))
             Hok).
  - exact (W18V.sites_met_from T L1 L r HL Hok).
Qed.

Theorem sched_ret_trailing_ret_wk_observably :
  sched_ret_trailing_ret_wk_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany
    Hrk Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck
    Hwk.
  destruct (sched_ret_trailing_analysis_within flag u e T cannot_change pdc
              Hpu Htc Hco Hpr HL Hup)
    as (r & Hok & Haw).
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                (fun _ => false) u e T no_local_slots_only
                (or_introl (fun _ => eq_refl))) as Hlrs.
  destruct (FlambdaReaperUnboxingRefinesWithin3Proofs.analysis_within_closed
              (fun _ => false) r _ _ T Haw (proj2 HL) Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_flow3_wk flag (fun _ => false) u e T _ cannot_change
           dominated to_unbox pdc nr slots no_local_slots_only Hfrag
           (proj2 HL) Hfrag1 Hc1 Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin3Proofs
            .analysis_within_used_reach_covered
              (fun _ => false) r _ _ T e Hok Haw)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag (fun _ => false) u e T cannot_change pdc
              no_local_slots_only Hfrag Hany Hrk Hwf Hone (proj2 HL) Hlrs
              Hexact Hccc Hwid)
           Hwk).
Qed.

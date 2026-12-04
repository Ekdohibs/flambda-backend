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

(* The proofs of the statements of
   FlambdaReaperUnboxingRefinesWithin17RetSpec.v. Nothing here needs
   review.

   [ret_code_ok] gives, of each code of the unit, what
   FlambdaReaperUnboxingRefinesWithin17RetIndProofs.ret_unit_facts asks
   ([ret_code_kept]); [ret_call_args_ok], of each call, that the first
   rebuild gives the arguments of the unit ([ret_call_kept],
   [ret_call_changed], as in FlambdaReaperUnboxingRefinesWithin17CcProofs.v).
   The statements then follow as those of
   FlambdaReaperUnboxingRefinesWithin17CcProofs.v do. The example is
   computed. *)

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
  FlambdaReaperUnboxingRefinesWithin17RetIndProofs.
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
  FlambdaReaperUnboxingRefinesWithin17Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W17P.
  Import FlambdaReaperUnboxingRefinesWithin17Proofs.
  Abbreviation ret_tables_flow3_wk := ret_tables_flow3_wk (only parsing).
  Abbreviation well_formed_code_closed :=
    well_formed_code_closed (only parsing).
End W17P.
Module UE.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
End UE.

(* Each code of a unit that passes [ret_code_ok]. *)
Lemma ret_code_kept (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (ucids : list code_id) (e : expr) :
  ret_code_ok sol cc cds ucids e = true ->
  ∀ id params mc ret exn md body,
    Bind_code id (Code params mc ret exn md body) ∈ unit_bindings e ->
    cm_is_tupled md = false
    ∧ ret_code sol ucids cc cds id params ret exn md
    ∧ match code_calling_convention_change sol cc cds ucids id md with
      | Not_changing_calling_convention => True
      | Changing_calling_convention _ rds =>
        length rds = length (unarize (cm_result_arity md))
      end.
Proof.
  intros H id params mc ret exn md body Hin.
  unfold ret_code_ok in H. rewrite forallb_forall in H.
  specialize (H _ Hin). cbv beta iota in H.
  apply andb_true_iff in H as [H Hch]. apply andb_true_iff in H as [Ht Hre].
  apply negb_true_iff in Ht, Hre.
  split; [ exact Ht | ]. unfold ret_code.
  assert (Hne : ret <> exn)
    by (intros ->; rewrite Pos.eqb_refl in Hre; discriminate Hre).
  destruct (code_calling_convention_change sol cc cds ucids id md)
    as [ | pds rds];
    [ split; [ split; [ exact Hne | left; reflexivity ] | exact I ] | ].
  apply andb_true_iff in Hch as [Hch Hl].
  apply andb_true_iff in Hch as [Hch Hr].
  apply andb_true_iff in Hch as [Hp Hk].
  destruct (kept_then_deleted_shape pds Hp) as (ks & m & ->).
  destruct (kept_then_deleted_shape rds Hk) as (ks' & m' & ->).
  apply Nat.leb_le in Hl. rewrite length_kept_deleted in Hl.
  split; [ | apply Nat.eqb_eq; exact Hr ].
  split; [ exact Hne | right ].
  exists ks, m, ks', m'. split; [ reflexivity | exact Hl ].
Qed.

(* A call that passes [ret_call_args_ok], of code that keeps its calling
   convention. *)
Lemma ret_call_kept (F : facts) (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (ucids : list code_id)
    (codes : finite_map code_metadata) (ap : apply_expr) :
  apply_calling_convention_change F sol cc cds ucids codes ap
  = Not_changing_calling_convention ->
  ret_call_args_ok F sol cc cds ucids codes ap = true ->
  args_kept F sol ap = true.
Proof. intros Hn H. unfold ret_call_args_ok in H. rewrite Hn in H. exact H.
Qed.

(* A call that passes [ret_call_args_ok], of code that changes. *)
Lemma ret_call_changed (F : facts) (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (ucids : list code_id)
    (codes : finite_map code_metadata) (en : rebuild_env) (ap : apply_expr)
    (pds rds : list param_decision) :
  apply_calling_convention_change F sol cc cds ucids codes ap
  = Changing_calling_convention pds rds ->
  ret_call_args_ok F sol cc cds ucids codes ap = true ->
  length rds = length (unarize (ap_return_arity ap))
  ∧ Forall2 (arg_le (fun _ => False)) (changed_args sol en ap pds)
      (firstn (length (changed_args sol en ap pds)) (ap_args ap)).
Proof.
  intros Hch H. unfold ret_call_args_ok in H. rewrite Hch in H.
  apply andb_true_iff in H as [H Hu]. apply andb_true_iff in H as [H Hp].
  apply andb_true_iff in H as [H Hn]. apply andb_true_iff in H as [H Ha].
  apply andb_true_iff in H as [Hr Hs].
  apply Nat.eqb_eq in Hr, Ha, Hn.
  split; [ exact Hr | ].
  destruct (kept_then_deleted_shape pds Hp) as (ks & m & ->).
  rewrite length_kept_deleted in Hn.
  rewrite kept_kinds_kept_deleted in Hu.
  unfold changed_args, group_by_parameter.
  rewrite (group_by_sizes_ones _ (ap_args ap) Hs Ha).
  rewrite (group_by_sizes_ones _ (map Keep ks ++ repeat Delete m) Hs)
    by (rewrite length_kept_deleted; lia).
  rewrite (changed_args_prefix sol en ks m (ap_args ap)) by lia.
  rewrite forallb_forall in Hu.
  rewrite (map_ext_in (rewrite_simple sol en) (fun s => s))
    by (intros s Hs'; exact (simple_used_rewrite sol en s (Hu s Hs'))).
  rewrite map_id, firstn_length_firstn. apply forall2_arg_le_refl.
Qed.

(* [ret_trailing_analysis_within_statement] for tables that pass [tables_ok]. *)
Lemma ret_trailing_analysis_within_g :
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    ret_code_ok (solution_of_tables T) (fun n => mem_node n cannot_change)
      (unit_code_deps flag u e) (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (ret_call_args_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    ret_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e) e
    = true ->
    tables_ok (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.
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
              (ret_code_kept _ _ _ _ e Htc) Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1. rewrite HF in HL, Hup |- *.
  apply (FlambdaReaperUnboxingRefinesWithin4Proofs.within_poison_analysis_within
           (fun _ => false) r (facts_of_list L1) (facts_of_list L) T Hup).
  - exact (facts_within_eq (fun _ => false) T _ L1 L r (fun _ => False)
             eq_refl
             (FlambdaReaperSolutionProofs.check_closed_sound _ _ T (proj1 HL))
             Hok).
  - exact (sites_met_from_g T L1 L r HL Hok).
Qed.

Theorem ret_trailing_analysis_within : ret_trailing_analysis_within_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Htc Hco Hpr HL Hup.
  exact (ret_trailing_analysis_within_g flag u e T cannot_change pdc Hpu Htc Hco
           Hpr (least_tables_ok _ _ HL) Hup).
Qed.

(* [ret_trailing_ret_wk_refines_observably_statement] for tables that pass
   [tables_ok]. *)
Lemma ret_trailing_ret_wk_refines_observably_g :
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (slots : slot_kinds),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    ret_code_ok (solution_of_tables T) (fun n => mem_node n cannot_change)
      (unit_code_deps flag u e) (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (ret_call_args_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    ret_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e) e
    = true ->
    tables_ok (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany
    Hrk Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck
    Hwk.
  destruct (ret_trailing_analysis_within_g flag u e T cannot_change pdc Hpu Htc
              Hco Hpr HL Hup)
    as (r & Hok & Haw).
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                (fun _ => false) u e T no_local_slots_only
                (or_introl (fun _ => eq_refl))) as Hlrs.
  destruct (FlambdaReaperUnboxingRefinesWithin3Proofs.analysis_within_closed
              (fun _ => false) r _ _ T Haw (proj1 HL) Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_flow3_wk flag (fun _ => false) u e T _ cannot_change
           dominated to_unbox pdc nr slots no_local_slots_only Hfrag
           (proj1 HL) Hfrag1 Hc1 Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin3Proofs
            .analysis_within_used_reach_covered
              (fun _ => false) r _ _ T e Hok Haw)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag (fun _ => false) u e T cannot_change pdc
              no_local_slots_only Hfrag Hany Hrk Hwf Hone (proj1 HL) Hlrs
              Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem ret_trailing_ret_wk_refines_observably :
  ret_trailing_ret_wk_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany Hrk
    Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck Hwk.
  exact (ret_trailing_ret_wk_refines_observably_g flag u e T cannot_change
           dominated to_unbox pdc nr slots Hfrag Hany Hrk Hwf Hone Hexact Hccc
           Hwid Hfrag1 Hpu Htc Hco Hpr (least_tables_ok _ _ HL) Hup Hcalls
           Hcheck Hwk).
Qed.

Theorem ret_result_example : ret_result_example_statement.
Proof.
  unfold ret_result_example_statement.
  change RetResultExample.facts
    with (traverse_unit Auto UE.interface RetResultExample.unit_expr).
  assert (HT : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface RetResultExample.unit_expr)
                 RetResultExample.tables)
    by (apply (FlambdaReaperLeastProofs.check_least_sound _ _ 100);
        vm_compute; reflexivity).
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  refine (ret_trailing_ret_wk_refines_observably Auto UE.interface
            RetResultExample.unit_expr RetResultExample.tables [] [] [] true
            (fun _ => false) [] _ _ _ _ _ _ _ _ _ _ _ _ _ HT _ _ _ _);
    vm_compute; reflexivity.
Qed.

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

(* The statements of FlambdaReaperCodeAgeSpec.v that take a least
   solution, for the tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.v) in its place.

   This file is to be reviewed: the statements. The proofs are in
   FlambdaReaperCodeAgeScheduleProofs.v, which needs no review.

   The four statements compose the statements of the rebuild for the
   least solution with the machine of the code age relation; their
   proofs read of the least solution only the checks that the statements
   of the rebuild ask (closed, [check_field_used_exact],
   [check_apply_widgets] with [Auto]), which the tables of the schedule
   pass (FlambdaReaperScheduleSpec.schedule_field_used_exact_statement,
   schedule_apply_widgets_statement). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperCallingConventionsSpec
  FlambdaCodeAgeCallsSpec FlambdaReaperCodeAgeSpec
  FlambdaReaperScheduleSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaCodeAgeRelation FlambdaCodeAgeRelationSpec.
Import ListNotations.

Definition schedule_rebuild_refines_aged_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    ~ behaves (State e [] [] empty_static_env empty_heap no_reads)
        Goes_wrong ->
    program_refines_observably_aged age_of e
      (rebuild_unit_from_tables (traverse_unit flag u e) T
         preserve_direct_calls e).

Definition schedule_rebuild_cc_auto_refines_aged_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool)
    (age_of : static_env -> Code_age_relation.t),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    ~ behaves (State e [] [] empty_static_env empty_heap no_reads)
        Goes_wrong ->
    program_refines_observably_aged age_of e
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T
         (derive_cannot_change (traverse_unit Auto u e) T)
         (unit_code_deps Auto u e) preserve_direct_calls e).

Definition schedule_rebuild_cc_fixed_refines_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (rel : Code_age_relation.t),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    program_refines_observably e
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T
         (age_fixed_table rel (derive_cannot_change (traverse_unit Auto u e) T))
         (unit_code_deps Auto u e) preserve_direct_calls e).

Definition schedule_rebuild_cc_fixed_refines_aged_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (preserve_direct_calls : bool) (rel : Code_age_relation.t)
    (age_of : static_env -> Code_age_relation.t),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    ~ behaves (State e [] [] empty_static_env empty_heap no_reads)
        Goes_wrong ->
    program_refines_observably_aged age_of e
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T
         (age_fixed_table rel (derive_cannot_change (traverse_unit Auto u e) T))
         (unit_code_deps Auto u e) preserve_direct_calls e).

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

(* The statements of the code that never returns with local fields
   (FlambdaReaperNeverReturnsSpec.v, those with [_local] and the
   [_local_cc] forms), for the tables of the compiler's schedule with the
   rule of the fix of local fields
   (FlambdaReaperScheduleLocalSpec.schedule_solution_local) in place of a
   least solution of the rules with the fix.

   This file is to be reviewed: the statements, each a copy of the
   statement of FlambdaReaperNeverReturnsSpec.v of its name without
   [schedule_], with [schedule_solution_local] in place of
   [least_solution_local]. The proofs are
   FlambdaReaperNeverReturnsScheduleLocalProofs.v, which needs no review.

   The proofs read three checks of the tables: closed,
   [check_apply_widgets] and [check_known_witnesses]
   (FlambdaReaperNeverReturnsScheduleSpec.v). The tables of the schedule
   with the fix pass the first two
   (FlambdaReaperScheduleLocalSpec.schedule_local_apply_widgets_statement)
   and the third ([schedule_local_known_witnesses_statement]), by the
   proof for the tables of the schedule: the rule of the fix concludes
   only [has_usage], which that proof does not read. Nothing is found
   false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperNeverReturnsSpec
  FlambdaReaperScheduleLocalSpec.
From OxCamlFlambda2 Require FlambdaReaperTupledSpec
  FlambdaReaperCallingConventionsSpec FlambdaReaperUnboxingSpec
  FlambdaReaperUnboxingRefinesClosuresSpec FlambdaReaperWrapperSpec.
Import ListNotations.

(* The tables of the schedule with the fix pass [check_known_witnesses]
   on the facts of the traversal with [Auto]. *)
Definition schedule_local_known_witnesses_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables),
    is_local_slots_only is_local ->
    schedule_solution_local is_local (traverse_unit Auto u e) T ->
    FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true.

Definition schedule_never_returns_derived_local_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution_local is_local (traverse_unit Auto u e) T ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    calls_unboxing_unchecked
      (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
      (traverse_unit Auto u e) T cannot_change (unit_code_deps Auto u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition schedule_repr_never_returns_derived_local_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution_local is_local (traverse_unit Auto u e) T ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    repr_unboxing_unchecked
      (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
      is_local (traverse_unit Auto u e) T cannot_change
      (unit_code_deps Auto u e) dominated to_unbox tcr e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit Auto u e) T
         cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition schedule_never_returns_local_cc_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    exn_handlers_well_formed e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution_local is_local (traverse_unit Auto u e) T ->
    calls_unboxing_unchecked
      (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
      (traverse_unit Auto u e) T cannot_change (unit_code_deps Auto u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) preserve_direct_calls e)
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition schedule_repr_never_returns_local_cc_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    exn_handlers_well_formed e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution_local is_local (traverse_unit Auto u e) T ->
    repr_unboxing_unchecked
      (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
      is_local (traverse_unit Auto u e) T cannot_change
      (unit_code_deps Auto u e) dominated to_unbox tcr e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) preserve_direct_calls e)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit Auto u e) T
         cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr
         preserve_direct_calls e).

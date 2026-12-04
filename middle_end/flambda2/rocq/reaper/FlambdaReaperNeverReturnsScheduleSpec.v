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

(* The statements of FlambdaReaperNeverReturnsSpec.v that take a least
   solution of the rules before the fix of local fields, for the tables
   of the compiler's schedule (FlambdaReaperScheduleSpec.v) in its place.

   This file is to be reviewed: the statements. The proofs are in
   FlambdaReaperNeverReturnsScheduleProofs.v, which needs no review.

   Those proofs read of the least solution three checks
   (FlambdaReaperNeverReturnsProofs.least_either_checks): that it is
   closed, [check_apply_widgets] (with [Auto]) and
   FlambdaReaperWrapperSpec.check_known_witnesses, which
   FlambdaReaperWrapperAutoSpec.traverse_known_witnesses_statement gives
   of a least solution. The tables of the schedule pass the first two
   (FlambdaReaperScheduleSpec.schedule_apply_widgets_statement) and the
   third ([schedule_known_witnesses_statement]): a source of a node that
   a call reads off its callee with the field of known arity comes, at
   the stage that concluded it, through an alias of that node, which a
   rule concluded from a constructor of the field of known arity (where
   the callee has any source, the read gives the node any source in the
   same step, and no source follows); what such a constructor holds is
   the witness of known arity of a code dep, or has any source as an
   input, which every stage with a tuple has; and the traversal puts
   nothing into the witness of a code dep but its constructors
   (FlambdaReaperWrapperAutoProofs.KnownWitnesses.unit_known), so that its
   only source is itself. With them the proofs go through as they are. *)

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
  FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperTupledSpec
  FlambdaReaperCallingConventionsSpec FlambdaReaperUnboxingSpec
  FlambdaReaperUnboxingRefinesClosuresSpec FlambdaReaperWrapperSpec.
Import ListNotations.

(* The tables of the schedule on the facts of any unit with [Auto] pass
   the check of the witnesses of known arity. *)
Definition schedule_known_witnesses_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables),
    is_local_slots_only is_local ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true.

Definition schedule_never_returns_derived_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    check_field_used_exact is_local (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    calls_unboxing_unchecked
      (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
      (traverse_unit Auto u e) T cannot_change (unit_code_deps Auto u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition schedule_never_returns_derived_refines_cc_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    exn_handlers_well_formed e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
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

Definition schedule_repr_never_returns_derived_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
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

Definition schedule_repr_never_returns_derived_refines_cc_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    exn_handlers_well_formed e = true ->
    keys_and_groups_ok e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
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

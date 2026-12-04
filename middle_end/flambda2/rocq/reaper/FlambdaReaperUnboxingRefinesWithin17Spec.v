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

(* The statements of the class with the return continuation of the unit
   described (FlambdaReaperUnboxingRefinesWithin16Spec.v), asking of the
   unit only.

   This file is to be reviewed: the statements and the examples. The
   proofs are in FlambdaReaperUnboxingRefinesWithin17Proofs.v, with
   FlambdaReaperUnboxingRefinesWithin17UnderProofs.v and
   FlambdaReaperUnboxingRefinesWithin17ClosedProofs.v, which need no
   review.

   The statements of FlambdaReaperUnboxingRefinesWithin16Spec.v ask three
   things of the rebuilt units: the code of both closed
   (FlambdaBindersSpec.code_closed, which FlambdaRunUnderSpec.v asks),
   and the first well-kinded (its exits by the return continuation of
   the unit carry one value of kind [Value]). Here they are asked of the
   unit instead: its code closed, which [well_formed_unit] says, and
   [well_kinded_unit] of it.

   - Code. Of closed code, the runs from a continuation environment read
     only that the code has no free continuation: a call runs the body
     under the two continuations of the call. Each rebuild makes, of a
     term, one whose free continuations are among those of the term, and
     keeps code with no free continuation so
     (FlambdaReaperUnboxingRefinesWithin17ClosedProofs.v). That the
     rebuilds keep the code closed, variables included, is not said: a
     variable that the rebuild keeps as it is (the callee of a call, an
     argument kept) has its binder kept only where the analysis gives it
     a use.
   - The exits of the first rebuilt unit. The first rebuilt unit refines
     the unit up to observation
     ([rebuild_cc_refines_observably_local_statement] of
     FlambdaReaperCallingConventionsSpec.v): an exit of it is one of the
     unit with values observed equal, or the unit goes wrong. Where the
     unit exits by its return continuation with one value of kind
     [Value] only (FlambdaWellKindedSpec.well_kinded_unit_exits_statement),
     so does the first rebuilt unit wherever the unit does not go wrong,
     and the run from the handler of the return continuation goes wrong
     only where the unit does: refinement of the unit by the second
     rebuilt unit up to observation needs nothing more.

   - [rebuild_unbox_unit_flow3_ret_kc_refines_cc_statement]:
     [rebuild_unbox_unit_flow3_ret_refines_cc_statement] with [code_closed]
     of the unit in place of that of both rebuilt units; its source is the
     first rebuilt unit, of which it still asks [well_kinded_unit].
   - [rebuild_unbox_unit_flow3_ret_wk_observably_statement]:
     [rebuild_unbox_unit_flow3_ret_refines_observably_statement] with
     [well_kinded_unit] of the unit in place of the three premises on the
     rebuilt units.
   - [cc_positions_flow3_ret_wk_refines_observably_statement],
     [cc_positions_auto_ret_wk_refines_observably_statement] and
     [cc_positions_never_ret_wk_refines_observably_statement]: the
     statements of the class of FlambdaReaperUnboxingRefinesWithin16Spec.v
     so.
   - [ret_wk_examples_statement]: the units of
     [cc_trailing_param_example_statement] and
     [cc_leading_param_example_statement] are well-kinded, and each
     refines its rebuilt unit up to observation by
     [cc_positions_auto_ret_wk_refines_observably_statement]. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaWellKindedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec
  FlambdaReaperUnboxingRefinesWithin16Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* [rebuild_unbox_unit_flow3_ret_refines_cc_statement] with the code of
   the unit closed in place of the code of both rebuilt units: the source
   of the refinement is the first rebuilt unit, so [well_kinded_unit] of
   it stays. *)
Definition rebuild_unbox_unit_flow3_ret_kc_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (slots : slot_kinds),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    used_reach_covered (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    code_closed e = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u)
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition rebuild_unbox_unit_flow3_ret_wk_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (slots : slot_kinds),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1
    = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    used_reach_covered (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_flow3_ret_wk_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)) (slots : slot_kinds),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_auto_ret_wk_refines_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)) (slots : slot_kinds),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    check_field_used_exact is_local (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map Auto u e T cannot_change preserve_direct_calls r)
         (traverse_unit Auto u
            (first_rebuild Auto u e T cannot_change preserve_direct_calls)))
      (traverse_unit Auto u e) T
    = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_never_ret_wk_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)) (slots : slot_kinds),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_ret_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      u (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

(* The units of [CcTrailingExample] and [CcLeadingExample] are
   well-kinded, and are instances of the class with the premises asked of
   the unit: least tables, the facts of the first rebuilt unit moved by
   [cc_position_map] within the unit's with the renamings of
   [ret_positions_examples_statement]. *)
Definition ret_wk_examples_statement : Prop :=
  well_kinded_unit []
    (unit_return FlambdaReaperUnboxing.Examples.interface)
    (unit_exn FlambdaReaperUnboxing.Examples.interface)
    CcTrailingExample.unit_expr
  = true
  ∧ well_kinded_unit []
      (unit_return FlambdaReaperUnboxing.Examples.interface)
      (unit_exn FlambdaReaperUnboxing.Examples.interface)
      CcLeadingExample.unit_expr
    = true
  ∧ program_refines_observably CcTrailingExample.unit_expr
      (rebuild_unit_unbox_fixed
         (RetExamples.facts CcTrailingExample.unit_expr)
         (RetExamples.tables CcTrailingExample.unit_expr) []
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcTrailingExample.unit_expr)
         [] [] true CcTrailingExample.unit_expr)
  ∧ program_refines_observably CcLeadingExample.unit_expr
      (rebuild_unit_unbox_fixed
         (RetExamples.facts CcLeadingExample.unit_expr)
         (RetExamples.tables CcLeadingExample.unit_expr) []
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingExample.unit_expr)
         [] [] true CcLeadingExample.unit_expr).

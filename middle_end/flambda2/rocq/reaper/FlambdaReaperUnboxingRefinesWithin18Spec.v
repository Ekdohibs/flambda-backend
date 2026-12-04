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

(* The statements of the class of
   FlambdaReaperUnboxingRefinesWithin15Spec.v and
   FlambdaReaperUnboxingRefinesWithin17Spec.v for the tables of the
   compiler's schedule (FlambdaReaperScheduleSpec.schedule_solution) in
   place of least tables, which cover the units on which the rules have
   no least solution (FlambdaReaperNoLeastSpec.v: a closure of code that
   the unit does not bind, called).

   This file is to be reviewed: the statements. The proofs are in
   FlambdaReaperUnboxingRefinesWithin18Proofs.v, which needs no review.

   What the route reads of least tables. The statements of the class with
   the map computed take least tables for one thing only: the map of
   [cc_position_map] meets [moved_positions_ok]
   ([reached_positions_ok_statement] of
   FlambdaReaperUnboxingRefinesWithin15Spec.v). The rest of the route
   asks the tables to be closed under the rules. Its proof reads of least
   tables:
   - chains of aliases: a usage [u] of [b] is an alias of [b], and a node
     is an alias of each of its sources, through aliases of the tables
     (FlambdaReaperUnboxingRefinesWithin13Proofs.usages_chain and
     [sources_chain]). These hold of the tables of the schedule: the
     rules that conclude a usage or a source at a stage read an alias of
     the stage, which the tables keep (an induction on the stages, with
     no guard read).
   - that a node with a source has no any source
     (FlambdaReaperUnboxingRefinesWithin15Proofs.sources_no_any_source).
     This does not hold of the tables of the schedule: a source concluded
     where the node had no any source stays when the node gets one later
     (a stale tuple). It is read of a node [x] given an argument that
     reads its code id into a node with a use, of which a witness [k]
     accepted by [witness_may_change] is a source with a use: [k] has
     [x] among its usages, and if [x] had any source, the rule
     [witness_any_source_usage] of
     [cannot_change_witness_calling_convention] would reach [k], which
     [witness_may_change] excludes. So the case on the guard gives the
     same conclusion.
   - the rules of [cannot_change_witness_calling_convention]
     ([witness_other_source], [witness_any_source_usage], any usage of the
     witness) read off the tables as they are, closed: nothing more.
   The premises [argument_witnesses_called] and
   [parameter_witnesses_sourced] hold, with [Auto] and with every flag
   respectively, of every unit in tables closed under the rules
   (FlambdaReaperUnboxingRefinesWithin15Spec.v), so of the tables of the
   schedule.

   - [sched_reached_positions_ok_statement]:
     [reached_positions_ok_statement] for the tables of the schedule.
   - [sched_cc_positions_within_statement]: [cc_positions_within_statement]
     so.
   - [sched_cc_positions_flow3_refines_cc_statement],
     [sched_cc_positions_flow3_observably_local_statement],
     [sched_cc_positions_flow3_refines_observably_statement],
     [sched_cc_positions_never_refines_cc_statement],
     [sched_cc_positions_never_observably_local_statement],
     [sched_cc_positions_never_refines_observably_statement] and
     [sched_cc_positions_auto_refines_observably_statement]: the seven
     statements of the class with the map computed of
     FlambdaReaperUnboxingRefinesWithin15Spec.v so.
   - [sched_positions_flow3_ret_wk_observably_statement],
     [sched_positions_auto_ret_wk_observably_statement] and
     [sched_positions_never_ret_wk_observably_statement]: the
     statements of the class with the return continuation of the unit
     described, asking of the unit only
     (FlambdaReaperUnboxingRefinesWithin17Spec.v), so.
   - [sched_external_call_example_statement]: the units of
     FlambdaReaperNoLeastSpec.ExternalCallExample (a closure [x63] of code
     99, which the unit does not bind, called with 1 at unknown arity, at
     known arity or directly), on which the rules have no least solution
     (FlambdaReaperNoLeastSpec.external_call_no_least_statement), meet
     every premise of [sched_positions_auto_ret_wk_observably_statement]
     with the tables of [inflate] (closed, so a solution of the
     schedule), the table [cannot_change] derived from them ([x63]) and
     no renaming; so each refines its rebuilt unit up to observation. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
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
  FlambdaReaperUnboxingRefinesWithin16Spec FlambdaReaperScheduleSpec
  FlambdaReaperNoLeastSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The map                                                                  *)
(* ======================================================================== *)

Definition sched_reached_positions_ok_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node))
    (K : list (node * list bool)) (F1 F : facts) (T : tables),
    schedule_solution (fun _ => false) F T ->
    argument_witnesses_called F T = true ->
    parameter_witnesses_sourced F T = true ->
    forallb (fun p => witness_may_change F T (fst p)) K = true ->
    analysis_within_read is_local r
      (move_positions (reached_position_map r T K F1) F1) F T
    = true ->
    analysis_within_pos is_local r (reached_position_map r T K F1) F1 F T
    = true.

Definition sched_cc_positions_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    analysis_within_pos is_local r
      (cc_position_map flag u e T cannot_change preserve_direct_calls r)
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Definition sched_cc_positions_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_cc_positions_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_cc_positions_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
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
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_cc_positions_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_cc_positions_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_cc_positions_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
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
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_cc_positions_auto_refines_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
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
    schedule_solution (fun _ => false) (traverse_unit Auto u e) T ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map Auto u e T cannot_change preserve_direct_calls r)
         (traverse_unit Auto u
            (first_rebuild Auto u e T cannot_change preserve_direct_calls)))
      (traverse_unit Auto u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition sched_positions_flow3_ret_wk_observably_statement : Prop :=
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
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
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

Definition sched_positions_auto_ret_wk_observably_statement : Prop :=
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
    schedule_solution (fun _ => false) (traverse_unit Auto u e) T ->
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

Definition sched_positions_never_ret_wk_observably_statement : Prop :=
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
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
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
(* A closure of code that the unit does not bind                            *)
(* ======================================================================== *)

Definition sched_external_call_example_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ ExternalCallExample.calls ->
    let e := ExternalCallExample.unit_expr ck in
    let F := traverse_unit Auto FlambdaReaperUnboxing.Examples.interface e in
    let T :=
      inflate FlambdaReaperUnboxing.Examples.no_local F 200 empty_tables in
    program_refines_observably e
      (rebuild_unit_unbox_fixed F T (derive_cannot_change F T)
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e)
         [] [] true e).

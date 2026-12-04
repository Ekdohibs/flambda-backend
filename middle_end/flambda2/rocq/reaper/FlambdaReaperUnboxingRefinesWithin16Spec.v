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

(* The check of the class with the return continuation of the unit
   described, so that a unit whose top level ends in a call that may
   return is of the class.

   This file is to be reviewed: the checks ([returns_values_to],
   [calls_unboxing_unit_flow3_ret_nr], [calls_unboxing_unit_never_ret_nr]),
   the statements and the examples. The proofs are in
   FlambdaReaperUnboxingRefinesWithin16Proofs.v, with
   FlambdaReaperUnboxingRefinesWithin16ExtProofs.v,
   FlambdaReaperUnboxingRefinesWithin16UnderProofs.v and
   FlambdaReaperUnboxingRefinesWithin16UcProofs.v, which need no review.

   [calls_unboxing_unit_flow3_nr]
   (FlambdaReaperUnboxingRefinesUnitFlowSpec.v) walks the unit with no
   continuation described, and asks the continuation of a call that may
   return to be one of those it describes ([call_ok_f3] of
   FlambdaReaperUnboxingRefinesReach3Spec.v): a call that returns to the
   return continuation of the unit fails it
   ([cc_examples_return_continuation_statement] of
   FlambdaReaperUnboxingRefinesWithin15CcSpec.v).
   [calls_unboxing_unit_flow3_ret_nr] is the same walk, started with the
   return continuation of the unit described as a continuation that may
   be returned to, with one parameter of kind [Value] kept with a use
   ([exn_pdescs], the description that the walk gives a way out of the
   unit taken as the exception continuation of a call), and asks besides
   that a call returning to it return values of kind [Value] only
   ([returns_values_to]). The walk then asks of a call that returns to
   the return continuation of the unit what it asks of a call that
   returns to a handler of one parameter kept with a use: results that
   the second rebuild does not unbox, so that no wrapper is needed.

   The run of the unit leaves by its return continuation, which no
   handler binds. The two runs of the rebuilt units are related as runs
   from a continuation environment that binds the return continuation of
   the unit to a handler that takes one value of kind [Value] and
   applies the return continuation to it
   (FlambdaRunUnderSpec.v: the run from such an environment is the run
   on its own, then, at an exit, what the environment binds the
   continuation to). That handler takes the value of an exit only where
   the first rebuilt unit leaves by its return continuation with one
   value of kind [Value]: [well_kinded_unit] of it says so
   (FlambdaWellKindedSpec.well_kinded_unit_exits_statement). The code of
   both rebuilt units is to be closed, as FlambdaRunUnderSpec.v asks.

   - [rebuild_unbox_unit_flow3_ret_refines_cc_statement] and
     [rebuild_unbox_unit_flow3_ret_refines_observably_statement]: the
     statements [rebuild_unbox_unit_flow3_refines_cc_statement] and
     [rebuild_unbox_unit_flow3_refines_observably_statement] with
     [calls_unboxing_unit_flow3_ret_nr], and [code_closed] of both
     rebuilt units and [well_kinded_unit] of the first.
   - [cc_positions_flow3_ret_refines_observably_statement],
     [cc_positions_auto_ret_refines_observably_statement] and
     [cc_positions_never_ret_refines_observably_statement]: the statements
     of the class (FlambdaReaperUnboxingRefinesWithin15Spec.v, with the
     facts of the first rebuilt unit moved by [cc_position_map]; with
     [Auto], least tables only; the last with code that never returns, as
     FlambdaReaperNeverReturnsSpec.v reads it, and
     [calls_unboxing_unit_never_ret_nr], the same change of
     [calls_unboxing_unit_never_nr]) with the new check and the same three
     premises.
   - [ret_examples_statement]: the units of
     [cc_trailing_param_example_statement] and
     [cc_leading_param_example_statement]
     (FlambdaReaperUnboxingRefinesWithin13CcSpec.v), whose call returns
     to the return continuation of the unit, pass the new check, with
     [cannot_change] empty and with code 20 in it, and each refines its
     rebuilt unit with no code in [cannot_change], up to observation.
   - [ret_positions_examples_statement]: the same units are of the class:
     least tables, the moved facts pass [analysis_within_read] with the
     renamings of FlambdaReaperUnboxingRefinesWithin13CcSpec.v and
     FlambdaReaperUnboxingRefinesWithin14Spec.v, and each refines its
     rebuilt unit by [cc_positions_auto_ret_refines_observably_statement]. *)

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
  FlambdaReaperUnboxingRefinesWithin15Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The check                                                                *)
(* ======================================================================== *)

(* Every call of [e] that returns to [r], outside code, returns values of
   kind [Value] only. *)
Fixpoint returns_values_to (r : continuation) (e : expr) {struct e}
    : bool :=
  match e with
  | Let _ _ _ body | Let_static _ body => returns_values_to r body
  | Let_cont_non_recursive _ h body =>
    handler_returns_values_to r h && returns_values_to r body
  | Let_cont_recursive handlers body =>
    forallb (fun '(_, h) => handler_returns_values_to r h) handlers
    && returns_values_to r body
  | Apply ap =>
    negb (Pos.eqb (ap_continuation ap) r)
    || forallb (kind_eqb Value) (unarize (ap_return_arity ap))
  | Apply_cont _ | Switch _ _ | Invalid => true
  end
with handler_returns_values_to (r : continuation)
    (h : continuation_handler) {struct h} : bool :=
  match h with
  | Handler _ _ handler => returns_values_to r handler
  end.

(* [calls_unboxing_unit_flow3_nr] with the return continuation of the unit
   described as a continuation that may be returned to, with one
   parameter of kind [Value] kept with a use, and every call that returns
   to it returning values of kind [Value]. *)
Definition calls_unboxing_unit_flow3_ret_nr (nr : code_id -> bool)
    (u : unit_interface) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node) (e : expr)
    : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  calls_expr_f3 F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    nr (flow_reach2 F T) (over_reach F T) (rem_reach F T) []
    [(unit_return u, (exn_pdescs, true))] e
  && check_unboxed_uses F T unboxed
  && returns_values_to (unit_return u) e.

(* [calls_unboxing_unit_never_nr] likewise. *)
Definition calls_unboxing_unit_never_ret_nr (nr : code_id -> bool)
    (u : unit_interface) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node) (e : expr)
    : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  calls_expr_n F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    nr (flow_reach2 F T) (over_reach F T) (rem_reach F T) []
    [(unit_return u, (exn_pdescs, true))] e
  && check_unboxed_uses F T unboxed
  && returns_values_to (unit_return u) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Definition rebuild_unbox_unit_flow3_ret_refines_cc_statement : Prop :=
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
    code_closed (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    code_closed
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e)
    = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u)
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition rebuild_unbox_unit_flow3_ret_refines_observably_statement : Prop :=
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
    code_closed (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    code_closed
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e)
    = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u)
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* [cc_positions_flow3_refines_observably_statement] and
   [cc_positions_auto_refines_observably_statement] of
   FlambdaReaperUnboxingRefinesWithin15Spec.v (the class, with the facts of
   the first rebuilt unit moved by [cc_position_map]) with the new check. *)
Definition cc_positions_flow3_ret_refines_observably_statement : Prop :=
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
    code_closed (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    code_closed
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e)
    = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u)
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_auto_ret_refines_observably_statement : Prop :=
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
    code_closed (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    code_closed
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e)
    = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u)
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_never_ret_refines_observably_statement : Prop :=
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
    code_closed (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    code_closed
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e)
    = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u)
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

(* The units of [CcTrailingExample] and [CcLeadingExample], whose call of
   code 20 returns to the return continuation 1 of the unit. *)
Module RetExamples.

Import FlambdaReaperUnboxing.Examples.

Definition facts (e : expr) : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface e.

Definition tables (e : expr) : FlambdaReaperGraphSpec.tables :=
  match compute_least no_local (facts e) 80 with
  | Some T => T
  | None => empty_tables
  end.

(* The first rebuilt unit, with no code in [cannot_change], and the
   tables of its analysis. *)
Definition first (e : expr) : expr :=
  first_rebuild Auto interface e (tables e) [] true.

Definition tables1 (e : expr) : FlambdaReaperGraphSpec.tables :=
  match compute_least no_local (facts (first e)) 80 with
  | Some T => T
  | None => empty_tables
  end.

(* The new check with the code deps of the unit, no unboxing, and the
   table [cannot_change]. *)
Definition check (e : expr) (cannot_change : list node) : bool :=
  calls_unboxing_unit_flow3_ret_nr (fun _ => false) interface (facts e)
    (tables e) cannot_change (unit_code_deps Auto interface e) [] [] e.

End RetExamples.

Definition ret_examples_statement : Prop :=
  RetExamples.check CcTrailingExample.unit_expr [] = true
  ∧ RetExamples.check CcTrailingExample.unit_expr
      [Node_code_id 20%positive]
    = true
  ∧ RetExamples.check CcLeadingExample.unit_expr [] = true
  ∧ RetExamples.check CcLeadingExample.unit_expr [Node_code_id 20%positive]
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

(* The same units are instances of the class: least tables, and the facts
   of the first rebuilt unit, moved by [cc_position_map], pass
   [analysis_within_read] with the renaming that shifts the made nodes
   from [m 7] ([CcTrailingExample.shift]) and, for the leading deletion,
   takes the parameter node [m 6] of the kept parameter to its node [m 7]
   in the unit ([CcLeadingPositions.r]); each refines its rebuilt unit up
   to observation by [cc_positions_auto_ret_refines_observably_statement]. *)
Definition ret_positions_examples_statement : Prop :=
  least_solution (fun _ => false)
    (RetExamples.facts CcTrailingExample.unit_expr)
    (RetExamples.tables CcTrailingExample.unit_expr)
  ∧ renaming_ok CcTrailingExample.shift CcTrailingExample.unit_expr = true
  ∧ analysis_within_read (fun _ => false) CcTrailingExample.shift
      (move_positions
         (cc_position_map Auto FlambdaReaperUnboxing.Examples.interface
            CcTrailingExample.unit_expr
            (RetExamples.tables CcTrailingExample.unit_expr) [] true
            CcTrailingExample.shift)
         (RetExamples.facts
            (RetExamples.first CcTrailingExample.unit_expr)))
      (RetExamples.facts CcTrailingExample.unit_expr)
      (RetExamples.tables CcTrailingExample.unit_expr)
    = true
  ∧ least_solution (fun _ => false)
      (RetExamples.facts CcLeadingExample.unit_expr)
      (RetExamples.tables CcLeadingExample.unit_expr)
  ∧ renaming_ok CcLeadingPositions.r CcLeadingExample.unit_expr = true
  ∧ analysis_within_read (fun _ => false) CcLeadingPositions.r
      (move_positions
         (cc_position_map Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingExample.unit_expr
            (RetExamples.tables CcLeadingExample.unit_expr) []
            true CcLeadingPositions.r)
         (RetExamples.facts (RetExamples.first CcLeadingExample.unit_expr)))
      (RetExamples.facts CcLeadingExample.unit_expr)
      (RetExamples.tables CcLeadingExample.unit_expr)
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

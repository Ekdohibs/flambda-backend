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

(* The statements of the changes of representation of closures that take
   the least tables of the first rebuilt unit
   (FlambdaReaperUnboxingRefinesClosuresReadSpec.v and
   FlambdaReaperUnboxingRefinesClosuresPairedSpec.v), for the tables of
   the compiler's schedule on it (FlambdaReaperScheduleSpec.v) in their
   place.

   This file is to be reviewed: the statements. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresScheduleProofs.v, which needs no
   review.

   Of the least tables [T1] of the first rebuilt unit, those statements
   read only that the rules derive each of their tuples, whatever the
   guards (FlambdaReaperUnboxingRefinesClosuresReadProofs
   .derivable_covered, [any_source_in], [sources_in]). The tables of the
   schedule are such: each tuple is concluded at a stage from tuples
   before it, and the rules derive it with no guard false
   (FlambdaReaperScheduleSpec.schedule_derivable_statement). So the flow
   of such tables at a callee is within that of every table closed for
   the same facts ([schedule_flow_below_statement]), they bring no code
   to a variable of no fact ([schedule_absent_flow_statement]), the
   check [read_link] gives the link for them
   ([schedule_read_link_upx_link_statement]), and the statements of
   round cf12 ([rebuild_repr_upx_read_*]) and their forms with the
   tables of the unit of round cf13 ([rebuild_repr_upx_tables_*]) hold
   with the tables of the schedule on the first rebuilt unit in place of
   the least ones ([rebuild_repr_upx_read_schedule_refines_cc_statement]
   and the others of that name).

   The calls in code with a use. Round cf13 reads, of the least tables
   of the unit, that a code id with a use has any usage
   (FlambdaReaperWrapperShapeSpec.traverse_used_code_ids_statement), so
   that the calls in code whose code id has a use are the live calls
   ([live_calls_used_statement], [read_link_of_tables_used_statement]).
   The tables of the schedule on the facts of any unit pass that check
   ([schedule_used_code_ids_statement]): the traversal puts a code id
   only into the field of the code id of a call witness, reads that
   field only into a node with any usage, and never reads off a code id
   nor gives it an argument, so each rule that concludes an alias from a
   code id, at whatever stage, concludes it into such a node, and a use
   of a code id is any usage of it. So the two statements hold for the
   tables of the schedule ([schedule_live_calls_used_statement],
   [schedule_read_link_of_tables_used_statement]).

   The forms [_with_types] of these statements also take a least
   solution of the unit itself, which the proofs of the reaper with
   types read for more: that no tuple is stale
   (FlambdaReaperLeastSpec.least_no_stale_statement), which the tables
   of the schedule need not be; they are not extended here. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresUnknownSpec
  FlambdaReaperUnboxingRefinesClosuresLinkSpec
  FlambdaReaperUnboxingRefinesClosuresReadSpec
  FlambdaReaperUnboxingRefinesClosuresPairedSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperScheduleSpec FlambdaReaperFixFailsSpec
  FlambdaReaperWrapperSpec.
Import ListNotations.

(* ======================================================================== *)
(* The tables of the schedule and the closed ones                           *)
(* ======================================================================== *)

(* The flow of the tables [T1] of the schedule on the facts [F1] is within
   that of every table [T'] closed for them. *)
Definition schedule_flow_below_statement : Prop :=
  ∀ (is_local : field -> bool) (F1 : facts) (T1 T' : tables) (known : bool)
    (f : variable) (id : code_id),
    FlambdaReaperScheduleSpec.schedule_solution is_local F1 T1 ->
    closed is_local (graph_of_facts F1) (solution_of_tables T') ->
    flow_reach2 F1 T1 known f id = true ->
    flow_reach2 F1 T' known f id = true.

(* The tables of the schedule bring no code to a variable of no fact. *)
Definition schedule_absent_flow_statement : Prop :=
  ∀ (is_local : field -> bool) (F1 : facts) (T1 : tables) (known : bool)
    (f : variable) (id : code_id),
    FlambdaReaperScheduleSpec.schedule_solution is_local F1 T1 ->
    mem_node (Node_variable f) (nodes_of_facts F1) = false ->
    flow_reach2 F1 T1 known f id = false.

(* With the check, the link holds for the tables of the schedule on the
   first rebuilt unit. *)
Definition schedule_read_link_upx_link_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T T1 : tables) (e : expr) (up : code_id -> bool)
    (cannot_change : list node),
    FlambdaReaperScheduleSpec.schedule_solution is_local F1 T1 ->
    analysis_within_read is_local r F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    renaming_ok r e = true ->
    read_link up cannot_change r F T F1 e = true ->
    upx_link up cannot_change F1 T1 e = true.

(* ======================================================================== *)
(* The calls in code with a use                                             *)
(* ======================================================================== *)

Definition schedule_used_code_ids_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables),
    is_local_slots_only is_local ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u e) T ->
    FlambdaReaperWrapperSpec.check_used_code_ids T = true.

Definition schedule_live_calls_used_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables),
    is_local_slots_only is_local ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u e) T ->
    live_calls (fun c => mem_node (Node_code_id c) (t_has_usage T)) e
    = live_calls (fun c => mem_node (Node_code_id c) (t_any_usage T)) e.

Definition schedule_read_link_of_tables_used_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (up : code_id -> bool) (r : list (node * node)) (F1 : facts),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u e) T ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    renaming_ok r e = true ->
    (∀ (ap : apply_expr) (f : variable),
       ap ∈ FlambdaReaperFixFailsSpec.calls_of e ->
       ap_callee ap = Var f ->
       ap_call_kind ap = Indirect_unknown_arity ->
       mem_node (Node_variable f) (nodes_of_facts F1) = true ->
       ap ∈ live_calls (fun c => mem_node (Node_code_id c) (t_has_usage T)) e
       ∧ mem_node (Node_variable f) (t_any_source T) = false) ->
    read_link up cannot_change r (traverse_unit flag u e) T F1 e = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The statements of FlambdaReaperUnboxingRefinesClosuresReadSpec.v and
   FlambdaReaperUnboxingRefinesClosuresPairedSpec.v with the tables [T1]
   of the schedule on the first rebuilt unit in place of its least
   tables. *)
Definition rebuild_repr_upx_read_schedule_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_read_schedule_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_read_schedule_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    read_link up cannot_change r (traverse_unit flag u e) T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_tables_schedule_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_tables_schedule_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_upx_tables_schedule_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (r : list (node * node)),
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
    repr_flow_upx_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    FlambdaReaperScheduleSpec.schedule_solution is_local
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    closures_resolved flag u e = true ->
    calls_live T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      e ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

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

(* The premise [callees_used] of
   FlambdaReaperUnboxingRefinesWithin6Spec.v derived for the units of the
   plain class of FlambdaReaperUnboxingRefinesWithin4Spec.v in their least
   tables, for every flag, [Auto] included; the finer check
   [analysis_within_rebuilt] for the class with no such premise; the
   arguments asked to be kept only at the calls that the first rebuild
   keeps; and a further form of the check whose tables with poison alias
   to the constants only the nodes that a rule on the facts of the first
   rebuilt unit may ask a constant.

   This file is to be reviewed: [kept_calls_ok], [asked_constant],
   [needed_unused], [needed_tables], [needed_constants_ok],
   [needed_poison_ok], [analysis_within_needed], the statements and the
   examples. The proofs
   are in FlambdaReaperUnboxingRefinesWithin7Proofs.v,
   FlambdaReaperUnboxingRefinesWithin7CalleeProofs.v,
   FlambdaReaperUnboxingRefinesWithin7SimProofs.v and
   FlambdaReaperUnboxingRefinesWithin7PoisonProofs.v, which need no
   review.

   Only [Auto] gives aliases on any source, at the direct calls
   ([add_apply]): on the callee of the call, a simple. The same step reads
   the field of known arity of the callee into the apply node of the call,
   which the traversal aliases to the witness of the call at top level, or
   by a propagate on the code id of the code that holds the call; the
   code id of the witness is read into a node with any usage. In the
   traversal of the first rebuilt unit, the code that holds a call is code
   that the first rebuild keeps, whose code id has a use; in the least
   tables of the unit a code id with a use has any usage
   ([traverse_used_code_ids_statement] of
   FlambdaReaperWrapperShapeSpec.v), so that the propagate holds. These
   facts, renamed, are facts of the unit or hold in its tables with poison
   ([plain_within_statement] of FlambdaReaperUnboxingRefinesWithin5Spec.v),
   and in the least tables the node that reads the code id of the witness
   has a use, and with it the witness, the apply node, and the callee.

   - [plain_callees_used_statement]: [callees_used] of the first rebuilt
     unit holds of a unit of the class in its least tables with no local
     field, every code of the unit in [cannot_change].
   - [plain_analysis_within_rebuilt_used_statement]:
     [plain_analysis_within_rebuilt_statement] of
     FlambdaReaperUnboxingRefinesWithin6Spec.v with no [callees_used]
     premise; [plain_rebuilt_used_flow3_refines_cc_statement] and the five
     other plain flow3 / never statements of that file likewise.

   The arguments: the statements above ask every call of the unit to keep
   its arguments ([unit_calls_ok] of [args_kept]), but the run of the
   first rebuilt unit traverses no call of the code that the rebuild
   deletes, which the unit's run traverses alone.
   [kept_calls_ok P sol e] asks [P] of the calls of the term of the unit
   and of the code whose code id has a use in [sol] (which the first
   rebuild keeps).
   - [plain_analysis_within_rebuilt_kept_statement]:
     [plain_analysis_within_rebuilt_used_statement] with [kept_calls_ok] of
     [args_kept] in place of [unit_calls_ok];
     [plain_rebuilt_kept_flow3_refines_cc_statement] and the five others
     likewise.
   - [auto_kept_example_statement]: [AutoExample] of
     FlambdaReaperUnboxingRefinesWithin5Spec.v, which fails [unit_calls_ok]
     of [args_kept] at its dead call, meets these premises with the flag
     [Auto], and passes the finer check.

   The constants with no any usage: [poisoned_tables] aliases every node
   with no use to the constants, and the rule [usages_alias] then asks the
   constants for the usages of such a node, which they need not have
   ([dead_read_statement] of FlambdaReaperUnboxingRefinesWithin6Spec.v).
   [needed_tables F T FF] aliases to the constants only the nodes with no
   use that a rule on the facts [FF] of the first rebuilt unit, renamed,
   may ask a constant ([asked_constant], [needed_unused]): those that [FF]
   aliases to the constants, those that read a field that [FF] gives a
   constant, and the parameters at a position where [FF] gives a constant
   as an argument. [needed_constants_ok] asks the usages of these nodes
   alone of the constants, and [analysis_within_needed] is
   [needed_poison_ok] and [facts_poison_ok].
   - [rebuilt_needed_statement]: [analysis_within_rebuilt] implies
     [analysis_within_needed].
   - [needed_closed_statement], [needed_used_reach_covered_statement] and
     the six flow3 / never statements ([needed_flow3_refines_cc_statement]
     and the others): those of FlambdaReaperUnboxingRefinesWithin6Spec.v
     with [analysis_within_needed], the tables [needed_tables] pulled back
     by the renaming being closed on the facts of the first rebuilt unit.
   - [dead_read_needed_statement]: the unit of [dead_read_statement] passes
     [analysis_within_needed] with no renaming.
   - [unused_parameter_statement]: a unit of the class with no any usage
     of the constants whose kept code reads a field of its parameter, which
     has no use, into a node that nothing uses: [analysis_within_rebuilt]
     fails for every renaming, and [analysis_within_needed] passes, no
     rule on the facts of the first rebuilt unit asking the parameter a
     constant.

   FlambdaReaperUnboxingRefinesWithin8Spec.v has a unit of the class with
   no any usage of the constants that fails [analysis_within_needed] for
   every renaming ([asked_constant] asks a parameter a constant at the
   position of a constant given to other code), a form of the check that
   asks a parameter a constant only by a call that reaches it, and the
   statements with the arguments asked to be kept only at the calls of
   the first rebuilt unit. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The callees of the direct calls                                          *)
(* ======================================================================== *)

(* [callees_used] of the first rebuilt unit, for a unit of the class in its
   least tables with no local field, for every flag. *)
Definition plain_callees_used_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    callees_used T
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
    = true.

(* ======================================================================== *)
(* The plain class with no premise on the callees                           *)
(* ======================================================================== *)

(* [plain_analysis_within_rebuilt_statement] of
   FlambdaReaperUnboxingRefinesWithin6Spec.v with no [callees_used]
   premise. *)
Definition plain_analysis_within_rebuilt_used_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_rebuilt (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin3Spec.v with the
   premises of [plain_analysis_within_rebuilt_used_statement] in place of
   [renaming_ok] and [analysis_within], with no local field. *)
Definition plain_rebuilt_used_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_used_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_used_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_used_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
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

Definition plain_rebuilt_used_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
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

Definition plain_rebuilt_used_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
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

(* ======================================================================== *)
(* The arguments of the calls that the first rebuild keeps                  *)
(* ======================================================================== *)

(* [unit_calls_ok] of FlambdaReaperUnboxingRefinesWithin5Spec.v asked only
   of the calls that the first rebuild keeps: those of the term of the
   unit and those of the code whose code id has a use in [sol]. *)
Definition kept_calls_ok (P : apply_expr -> bool) (sol : solution) (e : expr)
    : bool :=
  match e with
  | Let_static bindings body =>
    forallb
      (fun binding =>
         match binding with
         | Bind_code id c =>
           negb (s_has_usage sol (Node_code_id id))
           || calls_ok P (code_body c)
         | Bind_deleted_code _ | Bind_symbol _ _ => true
         end)
      bindings
    && calls_ok P body
  | _ => calls_ok P e
  end.

(* [plain_analysis_within_rebuilt_used_statement] with the arguments asked
   to be kept only at the calls that the first rebuild keeps. *)
Definition plain_analysis_within_rebuilt_kept_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_rebuilt (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin3Spec.v with the
   premises of [plain_analysis_within_rebuilt_kept_statement] in place of
   [renaming_ok] and [analysis_within], with no local field. *)
Definition plain_rebuilt_kept_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_kept_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_kept_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_rebuilt_kept_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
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

Definition plain_rebuilt_kept_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit flag u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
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

Definition plain_rebuilt_kept_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    kept_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (solution_of_tables T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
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

(* [AutoExample] of FlambdaReaperUnboxingRefinesWithin5Spec.v meets every
   premise of [plain_analysis_within_rebuilt_kept_statement] with the flag
   [Auto], but not [unit_calls_ok] of [args_kept], which the statements of
   FlambdaReaperUnboxingRefinesWithin6Spec.v ask: it fails at the dead
   call, in the code 21 that the first rebuild deletes. It passes the finer
   check with [auto_renaming]. *)
Definition auto_kept_example_statement : Prop :=
  plain_unit AutoExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound AutoExample.unit_expr) = true ->
       mem_node (Node_code_id id) AutoExample.cannot_change = true)
  ∧ plain_rebuild AutoExample.facts (solution_of_tables AutoExample.tables)
      true (should_preserve_of_flag Auto) AutoExample.unit_expr
    = true
  ∧ kept_calls_ok
      (args_kept AutoExample.facts (solution_of_tables AutoExample.tables))
      (solution_of_tables AutoExample.tables) AutoExample.unit_expr
    = true
  ∧ unit_calls_ok
      (args_kept AutoExample.facts (solution_of_tables AutoExample.tables))
      AutoExample.unit_expr
    = false
  ∧ least_solution (fun _ => false) AutoExample.facts AutoExample.tables
  ∧ s_any_usage (solution_of_tables AutoExample.tables) Node_all_constants
    = true
  ∧ renaming_ok auto_renaming AutoExample.unit_expr = true
  ∧ analysis_within_rebuilt (fun _ => false) auto_renaming
      AutoExample.facts1 AutoExample.facts AutoExample.tables
    = true.

(* ======================================================================== *)
(* Poison given only to the nodes of the first rebuilt unit                 *)
(* ======================================================================== *)

Section Needed.

Variable F : facts.
Variable T : tables.
(* The facts of the first rebuilt unit, renamed. *)
Variable FF : facts.

(* A rule on the facts of [FF] may ask [n] aliased to the constants: [FF]
   aliases it to the constants (by an alias, a propagate or an alias on
   any source), [n] reads a field that [FF] gives a constant, or [n] is a
   parameter at a position where [FF] gives a constant as an argument. *)
Definition asked_constant (n : node) : bool :=
  existsb (fun '(a, b) => node_eqb a n && node_eqb b Node_all_constants)
    (f_alias FF)
  || existsb
       (fun '(_, t, f) => node_eqb t n && node_eqb f Node_all_constants)
       (f_propagate FF)
  || existsb
       (fun '(_, t, f) => node_eqb t n && node_eqb f Node_all_constants)
       (f_alias_if_any_source FF)
  || existsb
       (fun '(t, relation, _) =>
          node_eqb t n
          && existsb
               (fun '(_, relation', f) =>
                  field_eqb relation' relation
                  && node_eqb f Node_all_constants)
               (f_constructor FF))
       (f_accessor FF)
  || existsb
       (fun '(_, i, t) =>
          node_eqb t n
          && existsb
               (fun '(f, i', _) =>
                  node_eqb f Node_all_constants && Nat.eqb i' i)
               (f_argument FF))
       (f_parameter FF).

(* The nodes with no use that a rule on the facts of [FF] may ask aliased
   to the constants. *)
Definition needed_unused : list node :=
  filter asked_constant (unused_nodes F T).

(* [poisoned_tables F T] of FlambdaReaperUnboxingRefinesWithin3Spec.v where
   only the nodes of [needed_unused] may be a constant: a node with no use
   that no rule on the facts of the first rebuilt unit asks a constant is
   aliased to nothing, and the rule [usages_alias] asks the constants for
   none of its usages. *)
Definition needed_tables : tables :=
  let U := unused_nodes F T in
  {| t_alias := t_alias T ++ map (fun n => (n, Node_all_constants))
                               needed_unused;
     t_any_usage := t_any_usage T;
     t_any_source := t_any_source T ++ U;
     t_has_usage := t_has_usage T;
     t_has_source := t_has_source T ++ U;
     t_usages := t_usages T;
     t_sources := t_sources T;
     t_reading_field := t_reading_field T;
     t_escaping_field := t_escaping_field T;
     t_field_used := t_field_used T |}.

Variable is_local : field -> bool.

Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation Q := (solution_of_tables needed_tables).
Local Abbreviation unused := (fun n => mem_node n (unused_nodes F T)).
Local Abbreviation consts := Node_all_constants.

(* [rebuilt_constants_ok] of FlambdaReaperUnboxingRefinesWithin6Spec.v with
   the usages asked of the constants only for the nodes of
   [needed_unused]. *)
Definition needed_constants_ok : bool :=
  s_any_usage P consts
  || forallb
       (fun '(a, u) =>
          negb (mem_node a needed_unused) || s_usages P consts u)
       (t_usages T)
     && forallb
          (fun '(b, relation, f) =>
             negb (node_eqb f consts) || negb (s_any_usage P b)
             || is_local relation)
          (f_constructor FF)
     && forallb
          (fun '(f, _, w) =>
             negb (node_eqb f consts) || negb (s_any_source P w))
          (f_argument FF).

(* [rebuilt_poison_ok] with [needed_constants_ok], and the aliases on any
   source of a node with no use asked in [needed_tables]. *)
Definition needed_poison_ok : bool :=
  needed_constants_ok
  && forallb (fun '(c, t, f) => negb (unused c) || s_alias Q t f)
       (f_alias_if_any_source FF)
  && forallb
       (fun '(f, _, b) =>
          (negb (unused f) || s_has_usage P b)
          && (negb (unused b) || s_any_usage P f))
       (f_argument FF)
  && forallb (fun '(b, _, f) => negb (unused f) || s_has_source P b)
       (f_constructor FF)
  && forallb (fun '(_, relation, b) => negb (unused b && is_local relation))
       (f_accessor FF).

End Needed.

(* The finer check with poison given only to the nodes of the first rebuilt
   unit. *)
Definition analysis_within_needed (is_local : field -> bool)
    (r : list (node * node)) (F1 F : facts) (T : tables) : bool :=
  needed_poison_ok F T (rename_facts r F1) is_local
  && facts_poison_ok is_local F T (rename_facts r F1).

(* [analysis_within_rebuilt] implies [analysis_within_needed]. *)
Definition rebuilt_needed_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_rebuilt is_local r F1 F T = true ->
    analysis_within_needed is_local r F1 F T = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin6Spec.v with
   [analysis_within_needed] in place of [analysis_within_rebuilt], and the
   tables [needed_tables] in place of [poisoned_tables]. *)
Definition needed_closed_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_needed is_local r F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    closed is_local (graph_of_facts F1)
      (solution_of_tables
         (pull_tables r (needed_tables F T (rename_facts r F1))))
    ∧ local_reads_used is_local (graph_of_facts F1)
        (solution_of_tables
           (pull_tables r (needed_tables F T (rename_facts r F1)))).

Definition needed_used_reach_covered_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables) (e : expr),
    renaming_ok r e = true ->
    analysis_within_needed is_local r F1 F T = true ->
    used_reach_covered F T F1
      (pull_tables r (needed_tables F T (rename_facts r F1))) e
    = true.

Definition needed_flow3_refines_cc_statement : Prop :=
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
    analysis_within_needed is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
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

Definition needed_flow3_observably_local_statement : Prop :=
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
    analysis_within_needed is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition needed_flow3_refines_observably_statement : Prop :=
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
    analysis_within_needed is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition needed_never_refines_cc_statement : Prop :=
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
    analysis_within_needed is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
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

Definition needed_never_observably_local_statement : Prop :=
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
    analysis_within_needed is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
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

Definition needed_never_refines_observably_statement : Prop :=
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
    analysis_within_needed is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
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

(* The unit of [dead_read_statement] of
   FlambdaReaperUnboxingRefinesWithin6Spec.v, which fails
   [analysis_within_rebuilt] for every renaming, passes
   [analysis_within_needed] with no renaming: [x10], which the first
   rebuild drops, is not aliased to the constants. *)
Definition dead_read_needed_statement : Prop :=
  s_any_usage (solution_of_tables DeadReadExample.tables) Node_all_constants
  = false
  ∧ analysis_within_needed (fun _ => false) [] DeadReadExample.facts1
      DeadReadExample.facts DeadReadExample.tables
    = true
  ∧ (∀ r : list (node * node),
       analysis_within_rebuilt (fun _ => false) r DeadReadExample.facts1
         DeadReadExample.facts DeadReadExample.tables
       = false).

(* ======================================================================== *)
(* An unused parameter of kept code, with no any usage of the constants     *)
(* ======================================================================== *)

(* Code 20 reads a field of its parameter [x30] into [x32], which nothing
   uses, and returns its closure; the unit binds the closure of the code
   and returns it, with the flag [Auto]. Nothing reads a constant. The
   first rebuild keeps the code (its closure escapes) and its parameter,
   and drops the read. *)
Module UnusedParamExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 32 Value
       (Prim (Unary (Block_load (Block_access_values None None Any_value)
                       Immutable 0)) [Var 30])
       (return_to 6 [Var 31])).

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (return_to 1 [Var 13])).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 60 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End UnusedParamExample.

(* The unit meets every premise of
   [plain_analysis_within_rebuilt_kept_statement] but the any usage of the
   constants, which it does not have. [x30] has no use and its own usages
   (it is the base of a read with no any usage), so that
   [analysis_within_rebuilt], whose tables alias [x30] to the constants,
   fails for every renaming; the first rebuilt unit names [x30] (as the
   parameter of the code that it keeps), but no rule on its facts asks
   [x30] a constant, and the unit passes [analysis_within_needed] with no
   renaming. *)
Definition unused_parameter_statement : Prop :=
  plain_unit UnusedParamExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound UnusedParamExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) UnusedParamExample.cannot_change = true)
  ∧ plain_rebuild UnusedParamExample.facts
      (solution_of_tables UnusedParamExample.tables) true
      (should_preserve_of_flag Auto) UnusedParamExample.unit_expr
    = true
  ∧ kept_calls_ok
      (args_kept UnusedParamExample.facts
         (solution_of_tables UnusedParamExample.tables))
      (solution_of_tables UnusedParamExample.tables)
      UnusedParamExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) UnusedParamExample.facts
      UnusedParamExample.tables
  ∧ s_any_usage (solution_of_tables UnusedParamExample.tables)
      Node_all_constants
    = false
  ∧ analysis_within_needed (fun _ => false) [] UnusedParamExample.facts1
      UnusedParamExample.facts UnusedParamExample.tables
    = true
  ∧ (∀ r : list (node * node),
       analysis_within_rebuilt (fun _ => false) r UnusedParamExample.facts1
         UnusedParamExample.facts UnusedParamExample.tables
       = false).

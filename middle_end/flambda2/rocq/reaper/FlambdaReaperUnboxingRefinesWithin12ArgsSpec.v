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

(* Arguments with a use that the mask of the rebuild drops: the plain
   statements of FlambdaReaperUnboxingRefinesWithin10Spec.v with arguments
   given poison ([plain_analysis_within_read_dropped_statement] and its
   six flow3 / never consequences, which ask [dropped_unused]: the
   arguments that the mask drops have no use) where an argument that the
   mask drops may have a use, if the parameters that its calls reach in
   the least tables at its position have none.

   This file is to be reviewed: [poison_args_ok], [dropped_reached], the
   example and the statements. The proofs are in
   FlambdaReaperUnboxingRefinesWithin12ArgsProofs.v, which needs no
   review.

   The mask of a call ([arguments_used_by_known_arity_call],
   [arguments_used_by_unknown_arity_call]) drops an argument where the
   parameters at its position of the code that the callee may be have no
   use; the argument may have a use elsewhere
   ([used_argument_example_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v: the argument is also given
   to [Opaque_identity]). What the check asks of an argument given
   poison is [poison_argument_ok] of
   FlambdaReaperUnboxingRefinesWithin3Spec.v: the call has a use, and the
   parameters at that position of the witnesses that the call reaches in
   the least tables (by the usages of the witness at the call, or the
   sources of the call at the witness: the rules [alias_parameter_usage]
   and [alias_argument_source]) are aliased to the constants in the
   poisoned tables. The proofs of
   FlambdaReaperUnboxingRefinesWithin10Proofs.v derive it from the
   argument having no use; here it is read off the least tables.
   - [poison_args_ok F T n]: at every call that [n] is an argument of,
     [poison_argument_ok] holds at its position.
   - [dropped_reached F T ap]: every argument of the call [ap] that the
     mask drops is a constant, has no use ([dropped_unused]), or meets
     [poison_args_ok]. [dropped_reached_of_unused_statement]:
     [dropped_unused] implies it.
   - [plain_analysis_within_read_poisoned_statement]: with the any usage
     of the constants, every unit of the plain class with
     [dropped_reached] at every call passes [analysis_within_read];
     [plain_poisoned_flow3_refines_cc_statement] and the five other
     [plain_poisoned_*] flow3 / never statements:
     [plain_dropped_flow3_refines_cc_statement] and the five others of
     FlambdaReaperUnboxingRefinesWithin10Spec.v with [dropped_reached] in
     place of [dropped_unused].
   - [used_argument_poisoned_statement]: the unit of
     [used_argument_example_statement], whose call fails
     [dropped_unused], meets [dropped_reached] at every call, and so
     every premise of [plain_analysis_within_read_poisoned_statement]; it
     meets [dropped_unused_reached] and [unused_args_no_usages] too.

   With no premise on the constants. [read_usages_ok] asks the usages of
   a parameter with no use that an argument given poison reaches, and
   [read_constants_ok] that a call given a constant has no any source
   (FlambdaReaperUnboxingRefinesWithin10Spec.v asks of the arguments with
   no use that they have no usages, [unused_args_no_usages], which
   together with their having no use gives both).
   - [poison_args_unused F T n]: at every call that [n] is an argument
     of, [poison_argument_ok] holds at its position, the call has no any
     source in the poisoned tables, and the parameters that it reaches
     there have no usages. [dropped_unused_reached F T ap]: every argument
     of [ap] that the mask drops is a constant, has no use, or meets
     [poison_args_unused].
   - [plain_read_nonvalue_poisoned_statement]:
     [plain_read_valued_dropped_statement] of
     FlambdaReaperUnboxingRefinesWithin10Spec.v with
     [dropped_unused_reached] in place of [dropped_unused] and
     [nonvalue_unused_ok] of FlambdaReaperUnboxingRefinesWithin12Spec.v
     in place of [valued_unit].
   - [used_read_poisoned_statement] ([UsedReadExample]): a unit whose
     argument [x15], a block that a [Let] reads (so that it has a use),
     is dropped by the mask of a direct call, the constants having no any
     usage, meets every premise of
     [plain_read_nonvalue_poisoned_statement] but [dropped_unused], and
     passes [analysis_within_read] with no renaming.

   FlambdaReaperUnboxingRefinesWithin13Spec.v derives [poison_args_ok]
   and [poison_args_unused] at the calls of known arity whose mask drops
   the argument from that mask, with the flag [Auto] ([dropped_masked],
   [dropped_unused_masked]). *)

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
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12Spec.
Import ListNotations.

(* ======================================================================== *)
(* The arguments given poison                                               *)
(* ======================================================================== *)

(* At every call that [n] is an argument of, given poison at that
   position, the call has a use and the parameters that it reaches there
   are aliased to the constants in the poisoned tables. *)
Definition poison_args_ok (F : facts) (T : tables) (n : node) : bool :=
  forallb
    (fun '(f, i, w) =>
       negb (node_eqb f n) || poison_argument_ok F T Node_all_constants i w)
    (f_argument F).

(* Every argument of [ap] that the mask drops is a constant, has no use,
   or meets [poison_args_ok]. *)
Definition dropped_reached (F : facts) (T : tables) (ap : apply_expr)
    : bool :=
  match ap_callee ap with
  | Const _ => true
  | Var _ | Symbol _ =>
    forallb
      (fun '(keep, s) =>
         keep
         || match s with
            | Const _ => true
            | Var _ | Symbol _ =>
              negb (s_has_usage (solution_of_tables T) (node_of_simple s))
              || poison_args_ok F T (node_of_simple s)
            end)
      (combine
         (match ap_call_kind ap with
          | Direct _ | Indirect_known_arity _ =>
            arguments_used_by_known_arity_call F (solution_of_tables T)
              (node_of_simple (ap_callee ap)) (ap_args ap)
          | Indirect_unknown_arity =>
            arguments_used_by_unknown_arity_call F (solution_of_tables T)
              (node_of_simple (ap_callee ap)) (ap_args_arity ap)
          end)
         (ap_args ap))
  end.

Definition dropped_reached_of_unused_statement : Prop :=
  ∀ (F : facts) (T : tables) (ap : apply_expr),
    dropped_unused F (solution_of_tables T) ap = true ->
    dropped_reached F T ap = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* [plain_analysis_within_read_dropped_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v with [dropped_reached] in
   place of [dropped_unused]. *)
Definition plain_analysis_within_read_poisoned_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok (dropped_reached (traverse_unit flag u e) T) e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The six plain flow3 / never statements with arguments given poison of
   FlambdaReaperUnboxingRefinesWithin10Spec.v with [dropped_reached] in
   place of [dropped_unused]. *)
Definition plain_poisoned_flow3_refines_cc_statement : Prop :=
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
      (dropped_reached (traverse_unit flag u e) T) e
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

Definition plain_poisoned_flow3_observably_local_statement : Prop :=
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
      (dropped_reached (traverse_unit flag u e) T) e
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

Definition plain_poisoned_flow3_refines_observably_statement : Prop :=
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
      (dropped_reached (traverse_unit flag u e) T) e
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

Definition plain_poisoned_never_refines_cc_statement : Prop :=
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
      (dropped_reached (traverse_unit flag u e) T) e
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

Definition plain_poisoned_never_observably_local_statement : Prop :=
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
      (dropped_reached (traverse_unit flag u e) T) e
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

Definition plain_poisoned_never_refines_observably_statement : Prop :=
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
      (dropped_reached (traverse_unit flag u e) T) e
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
(* With no premise on the constants                                         *)
(* ======================================================================== *)

(* At every call that [n] is an argument of: [poison_argument_ok] at its
   position, no any source of the call in the poisoned tables, and no
   usages of the parameters that the call reaches there. *)
Definition poison_args_unused (F : facts) (T : tables) (n : node) : bool :=
  forallb
    (fun '(f, i, w) =>
       negb (node_eqb f n)
       || (poison_argument_ok F T Node_all_constants i w
           && negb (s_any_source (solution_of_tables (poisoned_tables F T)) w)
           && forallb
                (fun '(b, i', t) =>
                   negb (Nat.eqb i' i
                         && ((s_usages (solution_of_tables T) b w
                              && negb (s_any_usage (solution_of_tables T) b))
                             || s_sources (solution_of_tables T) w b))
                   || forallb (fun '(x, _) => negb (node_eqb x t))
                        (t_usages T))
                (f_parameter F)))
    (f_argument F).

(* Every argument of [ap] that the mask drops is a constant, has no use,
   or meets [poison_args_unused]. *)
Definition dropped_unused_reached (F : facts) (T : tables) (ap : apply_expr)
    : bool :=
  match ap_callee ap with
  | Const _ => true
  | Var _ | Symbol _ =>
    forallb
      (fun '(keep, s) =>
         keep
         || match s with
            | Const _ => true
            | Var _ | Symbol _ =>
              negb (s_has_usage (solution_of_tables T) (node_of_simple s))
              || poison_args_unused F T (node_of_simple s)
            end)
      (combine
         (match ap_call_kind ap with
          | Direct _ | Indirect_known_arity _ =>
            arguments_used_by_known_arity_call F (solution_of_tables T)
              (node_of_simple (ap_callee ap)) (ap_args ap)
          | Indirect_unknown_arity =>
            arguments_used_by_unknown_arity_call F (solution_of_tables T)
              (node_of_simple (ap_callee ap)) (ap_args_arity ap)
          end)
         (ap_args ap))
  end.

(* [plain_read_valued_dropped_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v with [dropped_unused_reached]
   in place of [dropped_unused] and [nonvalue_unused_ok] in place of
   [valued_unit]. *)
Definition plain_read_nonvalue_poisoned_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    unit_calls_ok (dropped_unused_reached (traverse_unit flag u e) T) e
    = true ->
    unit_calls_ok callee_not_constant
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
    unused_args_no_usages (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* ======================================================================== *)
(* Example                                                                  *)
(* ======================================================================== *)

(* The unit of [used_argument_example_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v, whose argument [x15] has a
   use and is dropped by the mask of its call, meets [dropped_reached] at
   every call: the parameter [x30] of code 20, which the call reaches, has
   no use. It meets [dropped_unused_reached] too ([x30] has no usages, the
   call no any source), and [unused_args_no_usages]. *)
Definition used_argument_poisoned_statement : Prop :=
  unit_calls_ok
    (dropped_unused UsedArgExample.facts
       (solution_of_tables UsedArgExample.tables))
    UsedArgExample.unit_expr
  = false
  ∧ unit_calls_ok (dropped_reached UsedArgExample.facts UsedArgExample.tables)
      UsedArgExample.unit_expr
    = true
  ∧ s_has_usage (solution_of_tables UsedArgExample.tables)
      (Node_variable 15%positive)
    = true
  ∧ poison_args_ok UsedArgExample.facts UsedArgExample.tables
      (Node_variable 15%positive)
    = true
  ∧ unit_calls_ok
      (dropped_unused_reached UsedArgExample.facts UsedArgExample.tables)
      UsedArgExample.unit_expr
    = true
  ∧ unused_args_no_usages UsedArgExample.facts UsedArgExample.tables
    = true.

(* Code 21 returns its second parameter [x32]; its first, [x30], has no
   use. Code 22 returns its closure. The unit binds the closure [x13] of
   code 21, the closure [x16] of code 22 and the block [x15] that holds
   [x16], reads [x16] back off [x15] into [x17] (so that [x15] has a use),
   calls [x13] directly with [x15] and [x17], and returns the result, with
   the flag [Auto]. The first rebuild gives [x15] poison. *)
Module UsedReadExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code21 : code :=
  Code [30; 32] 31 6 7
    (make_code_metadata [Singleton Value; Singleton Value] [Singleton Value])
    (return_to 6 [Var 32]).

Definition code22 : code :=
  Code [33] 34 8 9 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 8 [Var 34]).

Definition unit_expr : expr :=
  Let_static [Bind_code 21 code21; Bind_code 22 code22]
    (Let 13 Value (Closure_of_set 40 [(40, 21)] [])
       (Let 16 Value (Closure_of_set 41 [(41, 22)] [])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [Var 16])
             (Let 17 Value
                (Prim (Unary (Block_load
                                (Block_access_values None None Any_value)
                                Immutable 0)) [Var 15])
                (Apply {| ap_callee := Var 13; ap_call_kind := Direct 21;
                          ap_args := [Var 15; Var 17];
                          ap_continuation := 1; ap_exn_continuation := 2;
                          ap_exn_extra_args := [];
                          ap_args_arity := [Singleton Value; Singleton Value];
                          ap_return_arity := [Singleton Value] |}))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 21; Node_code_id 22].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End UsedReadExample.

(* The unit meets every premise of
   [plain_read_nonvalue_poisoned_statement], and its argument [x15], which
   has a use, is dropped by the mask ([dropped_unused] fails, and the first
   rebuilt unit does not keep every argument); the constants have no any
   usage; and the unit passes [analysis_within_read] with no renaming. *)
Definition used_read_poisoned_statement : Prop :=
  plain_unit UsedReadExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound UsedReadExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) UsedReadExample.cannot_change = true)
  ∧ plain_rebuild UsedReadExample.facts
      (solution_of_tables UsedReadExample.tables) true
      (should_preserve_of_flag Auto) UsedReadExample.unit_expr
    = true
  ∧ unit_calls_ok
      (dropped_unused_reached UsedReadExample.facts UsedReadExample.tables)
      UsedReadExample.unit_expr
    = true
  ∧ unit_calls_ok callee_not_constant UsedReadExample.first = true
  ∧ least_solution (fun _ => false) UsedReadExample.facts
      UsedReadExample.tables
  ∧ nonvalue_unused_ok UsedReadExample.tables UsedReadExample.unit_expr
    = true
  ∧ returns_unused_ok UsedReadExample.facts UsedReadExample.tables = true
  ∧ unused_args_no_usages UsedReadExample.facts UsedReadExample.tables
    = true
  ∧ unit_calls_ok
      (dropped_unused UsedReadExample.facts
         (solution_of_tables UsedReadExample.tables))
      UsedReadExample.unit_expr
    = false
  ∧ unit_calls_ok
      (args_kept UsedReadExample.facts
         (solution_of_tables UsedReadExample.tables))
      UsedReadExample.first
    = false
  ∧ s_has_usage (solution_of_tables UsedReadExample.tables)
      (Node_variable 15%positive)
    = true
  ∧ s_any_usage (solution_of_tables UsedReadExample.tables)
      Node_all_constants
    = false
  ∧ analysis_within_read (fun _ => false) [] UsedReadExample.facts1
      UsedReadExample.facts UsedReadExample.tables
    = true.

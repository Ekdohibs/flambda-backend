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

(* The sites of an argument of FlambdaReaperUnboxingRefinesWithin13Spec.v
   with the two premises on the witness of the call derived from the
   traversal with [Auto] in place of checked: the witness of a call of
   known arity is put into by the widget of the call alone, and is called.

   This file is to be reviewed: [aliased_from_widget], [site_known],
   [known_sites_ok], [dropped_known], [site_known_unused],
   [known_sites_unused], [dropped_unused_known], the statements and the
   examples. The proofs are in
   FlambdaReaperUnboxingRefinesWithin14SitesProofs.v and
   FlambdaReaperUnboxingRefinesWithin14WitnessProofs.v, which need no
   review.

   [site_dropped F T i w] of FlambdaReaperUnboxingRefinesWithin13Spec.v
   asks, of a read [(a, known, n)] off the callee [n] with the field of
   known arity, that the witness [w] be put into by no fact but an alias
   or a propagate from [a] and have no any source as an input
   ([witness_only_from]), and that a node with any usage read the code id
   off [w] ([witness_called]). The traversal with [Auto] makes them so:
   the call makes [w] fresh, gives it the arguments of the call, reads its
   code id into a fresh node with any usage, and puts something into it by
   the alias (a propagate in code) from its widget alone; no other step
   puts anything into a node read for its code id. [site_known F T i w]
   asks only that [w] be an alias of [a] ([aliased_from_widget]) where the
   mask of a call off [n] drops [i].
   - [witness_of_traversal_statement]: in the facts of the traversal with
     [Auto], a node given an argument and aliased from a read off a node
     with the field of known arity meets [witness_only_from] and
     [witness_called].
   - [site_known_dropped_statement]: there, [site_known] at an argument
     fact implies [site_dropped]; [site_known_unused_dropped_statement]:
     [site_known_unused] implies [site_dropped_unused].
   - [dropped_known F T ap], [dropped_unused_known F T ap]:
     [dropped_masked] and [dropped_unused_masked] with [site_known] and
     [site_known_unused] in place of [site_dropped] and
     [site_dropped_unused] ([dropped_known_masked_statement],
     [dropped_unused_known_masked_statement]: they imply them on the facts
     of the traversal with [Auto]).
   - [plain_analysis_within_read_known_statement], the six
     [plain_known_*] flow3 / never statements,
     [plain_read_nonvalue_known_statement] and
     [plain_read_kinded_known_statement]: those of
     FlambdaReaperUnboxingRefinesWithin13Spec.v with [dropped_known] and
     [dropped_unused_known] in place of [dropped_masked] and
     [dropped_unused_masked].
   - [known_examples_statement]: the units of [masked_examples_statement]
     meet [dropped_known] at every call, the second
     [dropped_unused_known] too; the unit of
     [dropped_kept_example_statement] fails [dropped_known]. *)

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
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12KindsSpec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec
  FlambdaReaperUnboxingRefinesWithin13Spec.
Import ListNotations.

(* ======================================================================== *)
(* The sites of an argument                                                 *)
(* ======================================================================== *)

(* [w] is an alias of [a], or a propagate makes it one. *)
Definition aliased_from_widget (F : facts) (w a : node) : bool :=
  mem_pair w a (f_alias F)
  || existsb (fun '(_, to_, from) => node_eqb to_ w && node_eqb from a)
       (f_propagate F).

(* [w] is an alias of a node read off [n] with the field of known arity,
   and the mask of a call off [n] drops [i]. *)
Definition site_known (F : facts) (T : tables) (i : nat) (w : node)
    : bool :=
  existsb
    (fun '(a, f, n) =>
       field_eqb f (Field_call_witness Known_arity_code_pointer)
       && aliased_from_widget F w a
       && known_mask_drops F (solution_of_tables T) n i)
    (f_accessor F).

(* In the facts of the traversal with [Auto], a node given an argument and
   aliased from a node read off [n] with the field of known arity is put
   into by that node alone, and is called. *)
Definition witness_of_traversal_statement : Prop :=
  ∀ (u : unit_interface) (e : expr) (f : node) (i : nat) (w a n : node),
    In (f, i, w) (f_argument (traverse_unit Auto u e)) ->
    In (a, Field_call_witness Known_arity_code_pointer, n)
      (f_accessor (traverse_unit Auto u e)) ->
    aliased_from_widget (traverse_unit Auto u e) w a = true ->
    witness_only_from (traverse_unit Auto u e) w a = true
    ∧ witness_called (traverse_unit Auto u e) w = true.

Definition site_known_dropped_statement : Prop :=
  ∀ (u : unit_interface) (e : expr) (T : tables) (f : node) (i : nat)
    (w : node),
    In (f, i, w) (f_argument (traverse_unit Auto u e)) ->
    site_known (traverse_unit Auto u e) T i w = true ->
    site_dropped (traverse_unit Auto u e) T i w = true.

(* At every call that [n] is an argument of, [site_known] holds at its
   position, or [poison_argument_ok] does. *)
Definition known_sites_ok (F : facts) (T : tables) (n : node) : bool :=
  forallb
    (fun '(f, i, w) =>
       negb (node_eqb f n) || site_known F T i w
       || poison_argument_ok F T Node_all_constants i w)
    (f_argument F).

(* [dropped_masked] with [known_sites_ok] in place of [dropped_sites_ok]. *)
Definition dropped_known (F : facts) (T : tables) (ap : apply_expr)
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
              || known_sites_ok F T (node_of_simple s)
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

Definition dropped_known_masked_statement : Prop :=
  ∀ (u : unit_interface) (e : expr) (T : tables) (ap : apply_expr),
    dropped_known (traverse_unit Auto u e) T ap = true ->
    dropped_masked (traverse_unit Auto u e) T ap = true.

(* [site_known], and the parameters number [i] of the witnesses that the
   callee may hold have no usages. *)
Definition site_known_unused (F : facts) (T : tables) (i : nat) (w : node)
    : bool :=
  existsb
    (fun '(a, f, n) =>
       field_eqb f (Field_call_witness Known_arity_code_pointer)
       && aliased_from_widget F w a
       && known_mask_drops F (solution_of_tables T) n i
       && mask_params_unused F T n i)
    (f_accessor F).

Definition site_known_unused_dropped_statement : Prop :=
  ∀ (u : unit_interface) (e : expr) (T : tables) (f : node) (i : nat)
    (w : node),
    In (f, i, w) (f_argument (traverse_unit Auto u e)) ->
    site_known_unused (traverse_unit Auto u e) T i w = true ->
    site_dropped_unused (traverse_unit Auto u e) T i w = true.

(* At every call that [n] is an argument of, [site_known_unused] holds at
   its position, or [site_unused_reached] does. *)
Definition known_sites_unused (F : facts) (T : tables) (n : node) : bool :=
  forallb
    (fun '(f, i, w) =>
       negb (node_eqb f n) || site_known_unused F T i w
       || site_unused_reached F T i w)
    (f_argument F).

(* [dropped_unused_masked] with [known_sites_unused] in place of
   [dropped_sites_unused]. *)
Definition dropped_unused_known (F : facts) (T : tables) (ap : apply_expr)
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
              || known_sites_unused F T (node_of_simple s)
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

Definition dropped_unused_known_masked_statement : Prop :=
  ∀ (u : unit_interface) (e : expr) (T : tables) (ap : apply_expr),
    dropped_unused_known (traverse_unit Auto u e) T ap = true ->
    dropped_unused_masked (traverse_unit Auto u e) T ap = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* [plain_analysis_within_read_masked_statement] of
   FlambdaReaperUnboxingRefinesWithin13Spec.v with [dropped_known] in
   place of [dropped_masked]. *)
Definition plain_analysis_within_read_known_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok (dropped_known (traverse_unit Auto u e) T) e = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit Auto u
             (first_rebuild Auto u e T cannot_change preserve_direct_calls))
          (traverse_unit Auto u e) T
        = true.

(* The six [plain_masked_*] flow3 / never statements of
   FlambdaReaperUnboxingRefinesWithin13Spec.v with [dropped_known] in
   place of [dropped_masked]. *)
Definition plain_known_flow3_refines_cc_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit Auto u e) T = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok
      (dropped_known (traverse_unit Auto u e) T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition plain_known_flow3_observably_local_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit Auto u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok
      (dropped_known (traverse_unit Auto u e) T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition plain_known_flow3_refines_observably_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok
      (dropped_known (traverse_unit Auto u e) T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition plain_known_never_refines_cc_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit Auto u e) T = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok
      (dropped_known (traverse_unit Auto u e) T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps Auto u e))
      (traverse_unit Auto u e) T cannot_change (unit_code_deps Auto u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition plain_known_never_observably_local_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_local_reads_used (fun _ => false) (traverse_unit Auto u e) T = true ->
    check_field_used_exact (fun _ => false) (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok
      (dropped_known (traverse_unit Auto u e) T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps Auto u e))
      (traverse_unit Auto u e) T cannot_change (unit_code_deps Auto u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition plain_known_never_refines_observably_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok
      (dropped_known (traverse_unit Auto u e) T) e
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps Auto u e))
      (traverse_unit Auto u e) T cannot_change (unit_code_deps Auto u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

(* [plain_read_nonvalue_masked_statement] of
   FlambdaReaperUnboxingRefinesWithin13Spec.v with [dropped_unused_known]
   in place of [dropped_unused_masked]. *)
Definition plain_read_nonvalue_known_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok (dropped_unused_known (traverse_unit Auto u e) T) e
    = true ->
    unit_calls_ok callee_not_constant
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    nonvalue_unused_ok T e = true ->
    returns_unused_ok (traverse_unit Auto u e) T = true ->
    unused_args_no_usages (traverse_unit Auto u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit Auto u
             (first_rebuild Auto u e T cannot_change preserve_direct_calls))
          (traverse_unit Auto u e) T
        = true.

(* [plain_read_kinded_masked_statement] of
   FlambdaReaperUnboxingRefinesWithin13Spec.v with [dropped_unused_known]
   in place of [dropped_unused_masked]. *)
Definition plain_read_kinded_known_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok (dropped_unused_known (traverse_unit Auto u e) T) e
    = true ->
    unit_calls_ok callee_not_constant
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    kinded_unit e = true ->
    unused_args_no_usages (traverse_unit Auto u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit Auto u
             (first_rebuild Auto u e T cannot_change preserve_direct_calls))
          (traverse_unit Auto u e) T
        = true.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

(* The units of [masked_examples_statement] of
   FlambdaReaperUnboxingRefinesWithin13Spec.v meet [dropped_known] at every
   call, and the second [dropped_unused_known] too. The unit of
   [dropped_kept_example_statement], whose argument [x15] is dropped by the
   mask of one call and kept by that of another, fails [dropped_known] as
   it fails [dropped_masked]: what is derived here is the shape of the
   witness of a call, not the condition at the other calls. *)
Definition known_examples_statement : Prop :=
  unit_calls_ok (dropped_known UsedArgExample.facts UsedArgExample.tables)
    UsedArgExample.unit_expr
  = true
  ∧ unit_calls_ok
      (dropped_known UsedReadExample.facts UsedReadExample.tables)
      UsedReadExample.unit_expr
    = true
  ∧ unit_calls_ok
      (dropped_unused_known UsedReadExample.facts UsedReadExample.tables)
      UsedReadExample.unit_expr
    = true
  ∧ unit_calls_ok
      (dropped_known DroppedKeptExample.facts DroppedKeptExample.tables)
      DroppedKeptExample.unit_expr
    = false.

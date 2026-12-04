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

(* The arguments with a use that the mask of the rebuild drops, read off
   the mask: [dropped_reached] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v asks [poison_args_ok],
   read off the least tables at every call of the argument (the
   parameters that the witness of the call reaches through its usages and
   sources have no use); here it is derived from the mask that the
   rebuild computes, at each call, off the sources of the callee.

   This file is to be reviewed: [witness_only_from], [witness_called],
   [known_mask_drops], [site_dropped], [dropped_sites_ok],
   [dropped_masked], [site_unused_reached], [mask_params_unused],
   [site_dropped_unused], [dropped_sites_unused], [dropped_unused_masked],
   the statements and the examples. The proofs are in
   FlambdaReaperUnboxingRefinesWithin13Proofs.v, which needs no review.

   A call of known arity (traverse.ml, [make_known_arity_apply_widget])
   makes its witness [w], the argument facts [(s, i, w)], a node [called]
   with any usage that reads the code id off [w], and its widget [a],
   which reads the field of known arity off the callee [n]; [w] is an
   alias of [a] (a propagate in code). The mask of the call
   ([arguments_used_by_known_arity_call]) drops position [i] where [n] has
   no any source, no witness that the closures among its sources hold at
   that field has any source, and no parameter number [i] of those
   witnesses ([get_field_sources], [cofield_has_use]) has a use. The
   witnesses that [w] reaches in the least tables are what the rules
   alias [w] to through [a]: with the read of [a] off [n] the only fact
   that puts something into [a] but aliases that hold where [n] has any
   source ([check_widgets_read_only] of FlambdaReaperLeastSpec.v, which
   the traversal with [Auto] passes), those are the witnesses of the
   mask, or have no parameter with a use.
   - [witness_only_from F w a]: no fact puts anything into [w] but an
     alias or a propagate from [a]; [w] is the base of no parameter and
     has no any source as an input.
   - [witness_called F w]: a node with any usage reads the code id off
     [w], so that the call has a use.
   - [known_mask_drops F sol n i]: the mask of a call of known arity off
     [n] drops position [i].
   - [site_dropped F T i w]: [w] is only an alias of the widget of a call
     of known arity, whose mask drops [i], and is called.
   - [poison_argument_of_mask_statement]: in least tables of facts that
     pass [check_widgets_read_only], an argument fact [(s, i, w)] with
     [site_dropped F T i w] meets [poison_argument_ok] at [i] and [w].
   - [dropped_sites_ok F T n]: at every call that [n] is an argument of,
     [site_dropped] holds at its position, or [poison_argument_ok] does
     ([poison_args_of_sites_statement]: it implies [poison_args_ok]).
   - [dropped_masked F T ap]: [dropped_reached] with [dropped_sites_ok] in
     place of [poison_args_ok]: every argument of [ap] that the mask
     drops is a constant, has no use, or is dropped by the mask of every
     call of known arity that it is given to, but where
     [poison_argument_ok] holds ([dropped_reached_of_masked_statement]:
     it implies [dropped_reached]; [dropped_masked_of_reached_statement]:
     [dropped_reached] implies it).
   - [plain_analysis_within_read_masked_statement] and the six
     [plain_masked_*] flow3 / never statements: those of
     FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v with the flag [Auto]
     and [dropped_masked] in place of [dropped_reached].
   - [masked_examples_statement]: the units of
     [used_argument_example_statement] and [used_read_poisoned_statement]
     meet [dropped_masked] at every call, and their arguments with a use
     that the mask drops are given to one call; the second meets
     [dropped_unused_masked] too.
   - [dropped_kept_example_statement] ([DroppedKeptExample]): a unit of
     the class whose argument [x15], with a use, is dropped by the mask of
     one call and kept by that of another meets [site_dropped] at the
     first and so [poison_argument_ok] there, fails [dropped_masked] and
     [dropped_reached], and passes [analysis_within_read] with no
     renaming.

   With no premise on the constants. [poison_args_unused] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v asks moreover, at every
   call of the argument, that the call have no any source in the
   poisoned tables, which the mask gives (the witness is called, and
   anything with any source that the rules alias it to is a witness that
   the closures among the sources of the callee hold, which the mask
   reads), and that the parameters that it reaches have no usages, which
   the mask does not read: the parameters at that position of the
   witnesses that the sources of the callee hold, whether or not they
   have a source, are asked it ([mask_params_unused]).
   - [site_unused_reached F T i w]: what [poison_args_unused] asks at the
     call [w], at position [i]. [site_dropped_unused F T i w]:
     [site_dropped] with [mask_params_unused] of the callee.
     [dropped_sites_unused F T n]: at every call that [n] is an argument
     of, one of the two holds ([poison_args_unused_of_sites_statement]: it
     implies [poison_args_unused]).
   - [dropped_unused_masked F T ap]: [dropped_unused_reached] with
     [dropped_sites_unused] in place of [poison_args_unused]
     ([dropped_unused_reached_of_masked_statement],
     [dropped_unused_masked_of_reached_statement]).
   - [plain_read_nonvalue_masked_statement],
     [plain_read_kinded_masked_statement]:
     [plain_read_nonvalue_poisoned_statement] of
     FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v and
     [plain_read_kinded_poisoned_statement] of
     FlambdaReaperUnboxingRefinesWithin12KindsSpec.v with the flag [Auto]
     and [dropped_unused_masked] in place of [dropped_unused_reached].

   What [dropped_masked] asks beyond the mask of the call that drops the
   argument: that the argument is dropped by the masks of the other calls
   it is given to (the relation of the two runs of
   FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.v reads the
   condition on an argument given poison off its node, not off the call
   that gives it: [dropped_kept_example_statement]), and that the
   witnesses of those calls are put into by their widgets alone and
   called ([witness_only_from], [witness_called]), which the traversal
   makes so (the witness is a node that the call makes) but which is
   checked here, not derived. FlambdaReaperUnboxingRefinesWithin14SitesSpec.v
   derives them for the facts of the traversal with [Auto]. *)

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
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The sites of an argument                                                 *)
(* ======================================================================== *)

(* No fact puts anything into [w] but an alias or a propagate from [a]:
   [w] is the [to_] of no other alias or propagate, of no alias on any
   source, read, parameter or use, the base of no parameter, and has no
   any source as an input, by [any_source_if_used] or as a source of
   zero allocations. *)
Definition witness_only_from (F : facts) (w a : node) : bool :=
  forallb (fun '(to_, from) => negb (node_eqb to_ w) || node_eqb from a)
    (f_alias F)
  && forallb
       (fun '(_, to_, from) => negb (node_eqb to_ w) || node_eqb from a)
       (f_propagate F)
  && forallb (fun '(_, to_, _) => negb (node_eqb to_ w))
       (f_alias_if_any_source F)
  && forallb (fun '(to_, _, _) => negb (node_eqb to_ w)) (f_accessor F)
  && forallb (fun '(base, _, to_) => negb (node_eqb to_ w || node_eqb base w))
       (f_parameter F)
  && forallb (fun '(to_, _) => negb (node_eqb to_ w)) (f_use F)
  && negb (mem_node w (f_any_source F))
  && negb (mem_node w (f_zero_alloc_source F))
  && forallb (fun '(_, x) => negb (node_eqb x w)) (f_any_source_if_used F).

(* A node with any usage reads the code id off [w]. *)
Definition witness_called (F : facts) (w : node) : bool :=
  existsb
    (fun '(c, f, b) =>
       field_eqb f Field_code_id_of_call_witness && node_eqb b w
       && mem_node c (f_any_usage F))
    (f_accessor F).

(* The mask of a call of known arity off [n] drops position [i]
   ([arguments_used_by_call] with [Known_arity_code_pointer]). *)
Definition known_mask_drops (F : facts) (sol : solution) (n : node)
    (i : nat) : bool :=
  match get_direct_sources sol n with
  | Any_source => false
  | Sources callee_sources =>
    match get_field_sources F sol callee_sources
            (Field_call_witness Known_arity_code_pointer) with
    | Any_source => false
    | Sources witness_sources =>
      negb (cofield_has_use F sol witness_sources i)
    end
  end.

(* [w] is only an alias of a node read off [n] with the field of known
   arity, the mask of a call off [n] drops [i], and [w] is called. *)
Definition site_dropped (F : facts) (T : tables) (i : nat) (w : node)
    : bool :=
  existsb
    (fun '(a, f, n) =>
       field_eqb f (Field_call_witness Known_arity_code_pointer)
       && witness_only_from F w a
       && known_mask_drops F (solution_of_tables T) n i)
    (f_accessor F)
  && witness_called F w.

Definition poison_argument_of_mask_statement : Prop :=
  ∀ (F : facts) (T : tables) (f : node) (i : nat) (w : node),
    least_solution (fun _ => false) F T ->
    check_widgets_read_only F = true ->
    In (f, i, w) (f_argument F) ->
    site_dropped F T i w = true ->
    poison_argument_ok F T Node_all_constants i w = true.

(* At every call that [n] is an argument of, [site_dropped] holds at its
   position, or [poison_argument_ok] does (as at a call of unknown arity,
   whose widget [check_widgets_read_only] does not look at). *)
Definition dropped_sites_ok (F : facts) (T : tables) (n : node) : bool :=
  forallb
    (fun '(f, i, w) =>
       negb (node_eqb f n) || site_dropped F T i w
       || poison_argument_ok F T Node_all_constants i w)
    (f_argument F).

Definition poison_args_of_sites_statement : Prop :=
  ∀ (F : facts) (T : tables) (n : node),
    least_solution (fun _ => false) F T ->
    check_widgets_read_only F = true ->
    dropped_sites_ok F T n = true ->
    poison_args_ok F T n = true.

(* [dropped_reached] with [dropped_sites_ok] in place of
   [poison_args_ok]. *)
Definition dropped_masked (F : facts) (T : tables) (ap : apply_expr)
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
              || dropped_sites_ok F T (node_of_simple s)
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

Definition dropped_masked_of_reached_statement : Prop :=
  ∀ (F : facts) (T : tables) (ap : apply_expr),
    dropped_reached F T ap = true -> dropped_masked F T ap = true.

Definition dropped_reached_of_masked_statement : Prop :=
  ∀ (F : facts) (T : tables) (ap : apply_expr),
    least_solution (fun _ => false) F T ->
    check_widgets_read_only F = true ->
    dropped_masked F T ap = true ->
    dropped_reached F T ap = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* [plain_analysis_within_read_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v with the flag [Auto]
   and [dropped_masked] in place of [dropped_reached]. *)
Definition plain_analysis_within_read_masked_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok (dropped_masked (traverse_unit Auto u e) T) e = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit Auto u
             (first_rebuild Auto u e T cannot_change preserve_direct_calls))
          (traverse_unit Auto u e) T
        = true.

(* The six plain flow3 / never statements with arguments given poison of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v with the flag [Auto]
   and [dropped_masked] in place of [dropped_reached]. *)
Definition plain_masked_flow3_refines_cc_statement : Prop :=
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
      (dropped_masked (traverse_unit Auto u e) T) e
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

Definition plain_masked_flow3_observably_local_statement : Prop :=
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
      (dropped_masked (traverse_unit Auto u e) T) e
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

Definition plain_masked_flow3_refines_observably_statement : Prop :=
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
      (dropped_masked (traverse_unit Auto u e) T) e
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

Definition plain_masked_never_refines_cc_statement : Prop :=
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
      (dropped_masked (traverse_unit Auto u e) T) e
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

Definition plain_masked_never_observably_local_statement : Prop :=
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
      (dropped_masked (traverse_unit Auto u e) T) e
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

Definition plain_masked_never_refines_observably_statement : Prop :=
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
      (dropped_masked (traverse_unit Auto u e) T) e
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


(* ======================================================================== *)
(* With no premise on the constants                                         *)
(* ======================================================================== *)

(* What [poison_args_unused] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v asks at a call [w] that
   an argument is given to at position [i]. *)
Definition site_unused_reached (F : facts) (T : tables) (i : nat) (w : node)
    : bool :=
  poison_argument_ok F T Node_all_constants i w
  && negb (s_any_source (solution_of_tables (poisoned_tables F T)) w)
  && forallb
       (fun '(b, i', t) =>
          negb (Nat.eqb i' i
                && ((s_usages (solution_of_tables T) b w
                     && negb (s_any_usage (solution_of_tables T) b))
                    || s_sources (solution_of_tables T) w b))
          || forallb (fun '(x, _) => negb (node_eqb x t)) (t_usages T))
       (f_parameter F).

(* The parameters number [i] of the sources of what the sources of [n]
   hold at the field of known arity have no usages. *)
Definition mask_params_unused (F : facts) (T : tables) (n : node) (i : nat)
    : bool :=
  forallb
    (fun '(z, j, t) =>
       negb (Nat.eqb j i
             && existsb
                  (fun '(x, f, y) =>
                     field_eqb f (Field_call_witness Known_arity_code_pointer)
                     && s_sources (solution_of_tables T) n x
                     && s_sources (solution_of_tables T) y z)
                  (f_constructor F))
       || forallb (fun '(x, _) => negb (node_eqb x t)) (t_usages T))
    (f_parameter F).

(* [site_dropped], and the parameters number [i] of the witnesses that
   the callee may hold have no usages. *)
Definition site_dropped_unused (F : facts) (T : tables) (i : nat) (w : node)
    : bool :=
  existsb
    (fun '(a, f, n) =>
       field_eqb f (Field_call_witness Known_arity_code_pointer)
       && witness_only_from F w a
       && known_mask_drops F (solution_of_tables T) n i
       && mask_params_unused F T n i)
    (f_accessor F)
  && witness_called F w.

(* At every call that [n] is an argument of, [site_dropped_unused] holds
   at its position, or [site_unused_reached] does. *)
Definition dropped_sites_unused (F : facts) (T : tables) (n : node) : bool :=
  forallb
    (fun '(f, i, w) =>
       negb (node_eqb f n) || site_dropped_unused F T i w
       || site_unused_reached F T i w)
    (f_argument F).

Definition poison_args_unused_of_sites_statement : Prop :=
  ∀ (F : facts) (T : tables) (n : node),
    least_solution (fun _ => false) F T ->
    check_widgets_read_only F = true ->
    dropped_sites_unused F T n = true ->
    poison_args_unused F T n = true.

(* [dropped_unused_reached] with [dropped_sites_unused] in place of
   [poison_args_unused]. *)
Definition dropped_unused_masked (F : facts) (T : tables) (ap : apply_expr)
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
              || dropped_sites_unused F T (node_of_simple s)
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

Definition dropped_unused_masked_of_reached_statement : Prop :=
  ∀ (F : facts) (T : tables) (ap : apply_expr),
    dropped_unused_reached F T ap = true ->
    dropped_unused_masked F T ap = true.

Definition dropped_unused_reached_of_masked_statement : Prop :=
  ∀ (F : facts) (T : tables) (ap : apply_expr),
    least_solution (fun _ => false) F T ->
    check_widgets_read_only F = true ->
    dropped_unused_masked F T ap = true ->
    dropped_unused_reached F T ap = true.

(* [plain_read_nonvalue_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v with the flag [Auto]
   and [dropped_unused_masked] in place of [dropped_unused_reached]. *)
Definition plain_read_nonvalue_masked_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok (dropped_unused_masked (traverse_unit Auto u e) T) e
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

(* [plain_read_kinded_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12KindsSpec.v with the flag [Auto]
   and [dropped_unused_masked] in place of [dropped_unused_reached]. *)
Definition plain_read_kinded_masked_statement : Prop :=
  ∀ (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    plain_rebuild (traverse_unit Auto u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag Auto) e
    = true ->
    unit_calls_ok (dropped_unused_masked (traverse_unit Auto u e) T) e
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

(* The units of [used_argument_example_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v and of
   [used_read_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v, whose argument [x15]
   has a use and is dropped by the mask of their call ([dropped_unused]
   fails), meet [dropped_masked] at every call: [x15] is given to that
   call alone, whose witness is put into by its widget alone. The second,
   whose constants have no any usage, meets [dropped_unused_masked] too:
   the parameter [x30] of code 21 has no usages. *)
Definition masked_examples_statement : Prop :=
  unit_calls_ok (dropped_masked UsedArgExample.facts UsedArgExample.tables)
    UsedArgExample.unit_expr
  = true
  ∧ unit_calls_ok
      (dropped_unused UsedArgExample.facts
         (solution_of_tables UsedArgExample.tables))
      UsedArgExample.unit_expr
    = false
  ∧ unit_calls_ok
      (dropped_masked UsedReadExample.facts UsedReadExample.tables)
      UsedReadExample.unit_expr
    = true
  ∧ unit_calls_ok
      (dropped_unused UsedReadExample.facts
         (solution_of_tables UsedReadExample.tables))
      UsedReadExample.unit_expr
    = false
  ∧ unit_calls_ok
      (dropped_unused_masked UsedReadExample.facts UsedReadExample.tables)
      UsedReadExample.unit_expr
    = true.

(* Code 20 returns its closure, and its parameter [x30] has no use (the
   code of [used_argument_example_statement]); code 21 returns its
   parameter [x32]. The unit binds the closures [x13] of code 20 and [x16]
   of code 21 and the empty block [x15], binds the handler of the
   continuation 5, whose parameter [x17] is given to [Opaque_identity] and
   which calls [x16] directly with [x15] and returns the result, and
   calls [x13] directly with [x15], returning to 5; the flag is [Auto].
   The first rebuild gives [x15] poison at the call of code 20 and keeps
   it at the call of code 21. *)
Module DroppedKeptExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code21 : code :=
  Code [32] 33 8 9 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 8 [Var 32]).

Definition call20 : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 20;
     ap_args := [Var 15];
     ap_continuation := 5; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition call21 : apply_expr :=
  {| ap_callee := Var 16; ap_call_kind := Direct 21;
     ap_args := [Var 15];
     ap_continuation := 1; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 20 DroppedArgExample.code20; Bind_code 21 code21]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Closure_of_set 41 [(41, 21)] [])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Let_cont_non_recursive 5
                (Handler [17] (make_handler_metadata [Value])
                   (Let 18 Value
                      (Prim (Unary (Opaque_identity Value)) [Var 17])
                      (Apply call21)))
                (Apply call20))))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20; Node_code_id 21].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End DroppedKeptExample.

(* An argument with a use that the mask of one call drops and that of
   another keeps. The unit meets every premise of
   [plain_analysis_within_read_masked_statement] but [dropped_masked]:
   the site of [x15] at the call of code 20 (its witness [m 20]) meets
   [site_dropped] and so [poison_argument_ok], while its site at the call
   of code 21 (its witness [m 15]), whose parameter has a use, meets
   neither, so that [dropped_masked] and [dropped_reached] fail at the
   call of code 20. The unit passes [analysis_within_read] with no
   renaming: the check asks [poison_argument_ok] at the site given poison
   alone, and the relation of the two runs reads the condition on an
   argument given poison off its node. *)
Definition dropped_kept_example_statement : Prop :=
  plain_unit DroppedKeptExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound DroppedKeptExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) DroppedKeptExample.cannot_change = true)
  ∧ plain_rebuild DroppedKeptExample.facts
      (solution_of_tables DroppedKeptExample.tables) true
      (should_preserve_of_flag Auto) DroppedKeptExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) DroppedKeptExample.facts
      DroppedKeptExample.tables
  ∧ s_any_usage (solution_of_tables DroppedKeptExample.tables)
      Node_all_constants
    = true
  ∧ s_has_usage (solution_of_tables DroppedKeptExample.tables)
      (Node_variable 15%positive)
    = true
  ∧ site_dropped DroppedKeptExample.facts DroppedKeptExample.tables 0
      (Node_made 20%positive)
    = true
  ∧ poison_argument_ok DroppedKeptExample.facts DroppedKeptExample.tables
      Node_all_constants 0 (Node_made 20%positive)
    = true
  ∧ site_dropped DroppedKeptExample.facts DroppedKeptExample.tables 0
      (Node_made 15%positive)
    = false
  ∧ poison_argument_ok DroppedKeptExample.facts DroppedKeptExample.tables
      Node_all_constants 0 (Node_made 15%positive)
    = false
  ∧ unit_calls_ok
      (dropped_masked DroppedKeptExample.facts DroppedKeptExample.tables)
      DroppedKeptExample.unit_expr
    = false
  ∧ unit_calls_ok
      (dropped_reached DroppedKeptExample.facts DroppedKeptExample.tables)
      DroppedKeptExample.unit_expr
    = false
  ∧ analysis_within_read (fun _ => false) [] DroppedKeptExample.facts1
      DroppedKeptExample.facts DroppedKeptExample.tables
    = true.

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

(* The statements with parameters of kinds of values of
   FlambdaReaperUnboxingRefinesWithin10Spec.v and
   FlambdaReaperUnboxingRefinesWithin11Spec.v with, in place of
   [valued_unit], the premise that the parameters of handlers of kind
   [Region] or [Rec_info] have no usages in the tables, so that units
   whose handlers take a region or a [Rec_info] are in them.

   This file is to be reviewed: [no_usages], [params_ok],
   [unit_params_ok], [nonvalue_unused_ok], the examples and the
   statements. The proofs are in
   FlambdaReaperUnboxingRefinesWithin12Proofs.v,
   FlambdaReaperUnboxingRefinesWithin12ShapeProofs.v and
   FlambdaReaperUnboxingRefinesWithin12ReadsProofs.v, which need no
   review.

   The first rebuild keeps a parameter of a handler of kind [Region] or
   [Rec_info] whatever its use ([is_var_used]), and gives poison only to
   an argument of a kind of value with no use ([rewrite_simple]). Two
   parts of the proofs of the statements with [valued_unit] read it: the
   shape of the facts of the first rebuilt unit, whose aliases to the
   constants are of nodes with a use, with any usage, of the use of code
   with a use, or of the returns of a witness; and the reads of the
   returns of the calls into the parameters of their continuations,
   which the mask keeps. A parameter of kind [Region] or [Rec_info] with
   no use is in neither, and what both need of it is that it have no
   usages: the check [read_usages_ok] asks the usages of a node with no
   use that a fact of the first rebuilt unit alone aliases to the
   constants, and a read of a return into a node gives the node of the
   return the usages of that node. [region_param_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v is a unit whose parameter
   of kind [Region] has usages (it is read as a block), where the check
   fails.
   - [nonvalue_unused_ok T e]: every parameter of a handler of the unit,
     the bodies of its code included, is of a kind of value, or has no
     usages in [T] ([params_ok], with the kinds of the metadata as
     [valued_unit] reads them). [valued_nonvalue_statement]: a unit with
     [valued_unit] meets it in any tables.
   - [plain_read_nonvalue_statement]: [plain_read_valued_statement] of
     FlambdaReaperUnboxingRefinesWithin10Spec.v with [nonvalue_unused_ok]
     in place of [valued_unit].
   - [plain_returns_unused_nonvalue_statement]:
     [plain_returns_unused_statement] of
     FlambdaReaperUnboxingRefinesWithin11Spec.v with [nonvalue_unused_ok]
     in place of [valued_unit]: a read of the return of a call into a
     parameter of its continuation that the mask keeps with no use is
     into a node with no usages.
   - [plain_read_nonvalue_least_statement] and the six
     [plain_nonvalue_*] flow3 / never statements: the seven statements of
     FlambdaReaperUnboxingRefinesWithin11Spec.v with no premise on the
     constants ([plain_read_valued_least_statement] and the six
     [plain_least_*]) with [nonvalue_unused_ok] in place of
     [valued_unit].
   - [nonvalue_examples_statement]: the unit of [region_param_statement]
     fails [nonvalue_unused_ok]; the well-kinded unit of
     [region_kinded_example_statement] of
     FlambdaReaperUnboxingRefinesWithin11Spec.v, whose handler takes a
     region and ends it, meets it (ending a region uses it and reads
     nothing of it), and so the premises of
     [plain_read_nonvalue_least_statement]. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaWellKindedSpec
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
  FlambdaReaperUnboxingRefinesWithin11Spec.
Import ListNotations.

(* ======================================================================== *)
(* The premise                                                              *)
(* ======================================================================== *)

(* [n] has no usages in [T]. *)
Definition no_usages (T : tables) (n : node) : bool :=
  forallb (fun '(x, _) => negb (node_eqb x n)) (t_usages T).

(* Every parameter of a handler of a term, with its kind (a parameter with
   no kind in the metadata is of kind [Value]: [with_kinds]), passes
   [pk]. *)
Fixpoint params_ok (pk : variable -> flambda_kind -> bool) (e : expr)
    : bool :=
  match e with
  | Let _ _ _ body | Let_static _ body => params_ok pk body
  | Let_cont_non_recursive _ h body =>
    handler_params_ok pk h && params_ok pk body
  | Let_cont_recursive handlers body =>
    forallb (fun '(_, h) => handler_params_ok pk h) handlers
    && params_ok pk body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => true
  end
with handler_params_ok (pk : variable -> flambda_kind -> bool)
    (h : continuation_handler) : bool :=
  match h with
  | Handler params md body =>
    forallb (fun '(x, kind) => pk x kind)
      (with_kinds params (hm_params_kinds md))
    && params_ok pk body
  end.

(* The same of the unit: of the term and of the body of each code. *)
Definition unit_params_ok (pk : variable -> flambda_kind -> bool) (e : expr)
    : bool :=
  match e with
  | Let_static bindings body =>
    forallb
      (fun binding =>
         match binding with
         | Bind_code _ c => params_ok pk (code_body c)
         | Bind_deleted_code _ | Bind_symbol _ _ => true
         end)
      bindings
    && params_ok pk body
  | _ => params_ok pk e
  end.

(* Every parameter of a handler of the unit is of a kind of value, or has
   no usages in [T]. *)
Definition nonvalue_unused_ok (T : tables) (e : expr) : bool :=
  unit_params_ok
    (fun x kind => value_or_naked kind || no_usages T (Node_variable x)) e.

(* A unit whose parameters of handlers are of kinds of values meets it. *)
Definition valued_nonvalue_statement : Prop :=
  ∀ (T : tables) (e : expr),
    valued_unit e = true -> nonvalue_unused_ok T e = true.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* [plain_read_valued_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v with [nonvalue_unused_ok]
   in place of [valued_unit]. *)
Definition plain_read_nonvalue_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* [plain_returns_unused_statement] of
   FlambdaReaperUnboxingRefinesWithin11Spec.v with [nonvalue_unused_ok] in
   place of [valued_unit]. *)
Definition plain_returns_unused_nonvalue_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (preserve_direct_calls : bool),
    plain_unit e = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true.

(* [plain_read_valued_least_statement] and its six consequences of
   FlambdaReaperUnboxingRefinesWithin11Spec.v with [nonvalue_unused_ok] in
   place of [valued_unit]. *)
Definition plain_read_nonvalue_least_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

Definition plain_nonvalue_flow3_refines_cc_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_nonvalue_flow3_observably_local_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_nonvalue_flow3_refines_observably_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_nonvalue_never_refines_cc_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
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

Definition plain_nonvalue_never_observably_local_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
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

Definition plain_nonvalue_never_refines_observably_statement : Prop :=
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
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    nonvalue_unused_ok T e = true ->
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
(* Examples                                                                 *)
(* ======================================================================== *)

(* The unit of [region_param_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v fails [nonvalue_unused_ok]:
   its parameter [x17] of kind [Region], read as a block, has the usages
   [(x17, x17)]. The well-kinded unit of
   [region_kinded_example_statement] of
   FlambdaReaperUnboxingRefinesWithin11Spec.v meets it: [End_region] uses
   [x17] and reads nothing of it, so that [x17] has no usages; with the
   premises of [plain_no_constants] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v, it meets every premise of
   [plain_read_nonvalue_least_statement]. *)
Definition nonvalue_examples_statement : Prop :=
  let i := FlambdaReaperUnboxing.Examples.interface in
  nonvalue_unused_ok RegionParamExample.tables RegionParamExample.unit_expr
  = false
  ∧ s_usages (solution_of_tables RegionParamExample.tables)
      (Node_variable 17%positive) (Node_variable 17%positive)
    = true
  ∧ nonvalue_unused_ok RegionKindedExample.tables
      RegionKindedExample.unit_expr
    = true
  ∧ valued_unit RegionKindedExample.unit_expr = false
  ∧ plain_no_constants Auto i RegionKindedExample.unit_expr
      RegionKindedExample.tables [] true.

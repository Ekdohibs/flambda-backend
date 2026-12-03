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

(* The part of the check [analysis_within_read] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v on the usages of the
   constants, [read_usages_ok], for the plain class of
   FlambdaReaperUnboxingRefinesWithin4Spec.v with no premise on the any
   usage of the constants, which fails at a parameter of kind [Region],
   and holds where the parameters of handlers are of kinds of values and
   the nodes of the returns of the witnesses with no use have no usages;
   the plain statements with arguments given poison; and a call made
   direct with the flag [Auto].

   This file is to be reviewed: [valued_params], [valued_unit],
   [returns_unused_ok], [dropped_unused], [callee_not_constant],
   [unused_args_no_usages], the examples and the statements. The proofs are in
   FlambdaReaperUnboxingRefinesWithin10Proofs.v,
   FlambdaReaperUnboxingRefinesWithin10ShapeProofs.v,
   FlambdaReaperUnboxingRefinesWithin10PoisProofs.v,
   FlambdaReaperUnboxingRefinesWithin10SimProofs.v and
   FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.v, which need no
   review.

   [plain_read_usages_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v reduces the check, for every
   unit of the class with no premise on the constants, to
   [read_usages_ok]: the usages of the nodes of [read_unused] are usages
   of the constants, or the constants have any usage. A node of
   [read_unused] that a fact of the first rebuilt unit alone asks a
   constant is, among others, a parameter that the first rebuild keeps and
   to which it gives poison as the argument of an [Apply_cont]. The
   rebuild keeps a parameter of a handler where it has a use, where it is
   the first of an exception handler, and wherever its kind is [Region] or
   [Rec_info] ([is_var_used]), and gives poison to an argument of kind
   [Value] with no use ([rewrite_simple]). The class says nothing of the
   kinds, so that a variable of kind [Value] with no use may be the
   argument of a parameter of kind [Region] that the rebuild keeps.
   - [region_param_statement]: a unit of the class whose handler has a
     parameter [x17] of kind [Region], read by a [Let] whose variable has
     no use, and which the term applies to the empty block [x15], which
     has no use either, with no any usage of the constants. The first
     rebuild keeps [x17] and gives poison to the argument, so that the
     first rebuilt unit aliases [x17] to the constants, and [x17], with no
     use and the usages of its read, is in [read_unused] for every
     renaming that [renaming_ok] allows; its usages are those of [x15],
     not of the constants, and [read_usages_ok] and
     [analysis_within_read] fail for every such renaming. The same unit
     with a parameter of kind [Value] passes [analysis_within_read] with
     no renaming: the rebuild drops the parameter and the argument. The
     compiler is not given such a unit (a term of Flambda 2 gives a
     parameter of kind [Region] an argument of that kind); the check
     fails there for the kinds alone, not for what the rebuild does with
     the uses.

   The class with kinds of values. Where every parameter of a handler of
   the unit, the bodies of its code included, is of kind [Value] or
   [Naked_number] ([valued_unit]), the first rebuild keeps a parameter of
   a handler only where it has a use or is the first of an exception
   handler, and a [Let] of the class only where its variable has a use.
   The nodes that a fact of the first rebuilt unit alone asks a constant
   then have a use, any usage, or the use of code with a use (the first
   parameter of an exception handler), or are nodes of the returns of a
   witness (the return and exception continuations of code given poison
   by an [Apply_cont]), or are parameters of tupled code, whose tuple an
   [Is_int] read with any usage keeps alive, which then gives the
   constants any usage. [returns_unused_ok F T]: the nodes of the returns
   of the witnesses of the unit with no use have no usages in [T], a
   property of the least tables that the statements take as a premise.
   FlambdaReaperUnboxingRefinesWithin11Spec.v derives it for the class
   ([plain_returns_unused_statement]), and states the seven statements
   below without it ([plain_read_valued_least_statement] and the six
   [plain_least_*] statements).
   - [plain_read_valued_statement]: every unit of the class whose
     arguments the first rebuild keeps, with [valued_unit] and
     [returns_unused_ok] and no premise on the constants, passes
     [analysis_within_read]; [plain_valued_flow3_refines_cc_statement]
     and the five other [plain_valued_*] flow3 / never statements: those
     of FlambdaReaperUnboxingRefinesWithin8Spec.v with these premises in
     place of the any usage of the constants.
   - [valued_examples_statement]: the five units of
     [plain_examples_statement] of FlambdaReaperUnboxingRefinesWithin9Spec.v
     meet both premises; the unit of [region_param_statement] fails
     [valued_unit], and its variant with a parameter of kind [Value] meets
     both.

   Arguments given poison. Every plain statement of
   FlambdaReaperUnboxingRefinesWithin9Spec.v asks [unit_calls_ok] of
   [args_kept] on the first rebuilt unit: no argument is given poison.
   [dropped_unused F sol ap]: the arguments of the call [ap] that the mask
   of the rebuild drops ([arguments_used_by_known_arity_call],
   [arguments_used_by_unknown_arity_call]) are names with no use. Where
   the arguments that the mask drops have no use, at every call of the
   unit, the arguments given poison meet [poison_argument_ok]
   ([unused_argument_poison_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v).
   - [plain_read_usages_dropped_statement]:
     [plain_read_usages_statement] with [unit_calls_ok] of
     [dropped_unused] on the unit in place of [unit_calls_ok] of
     [args_kept] on the first rebuilt unit: with no premise on the
     constants, a renaming under which [analysis_within_read] is
     [read_usages_ok].
   - [plain_analysis_within_read_dropped_statement]: with the any usage of
     the constants, the class passes [analysis_within_read];
     [plain_dropped_flow3_refines_cc_statement] and the five other
     [plain_dropped_*] flow3 / never statements:
     [plain_rebuilt_first_flow3_refines_cc_statement] and the five others
     of FlambdaReaperUnboxingRefinesWithin8Spec.v with [dropped_unused] in
     place of [args_kept].
   - [dropped_example_statement]: the unit of
     [dropped_argument_example_statement] of
     FlambdaReaperUnboxingRefinesWithin9Spec.v meets every premise of
     [plain_read_usages_dropped_statement], and [read_usages_ok] holds
     there.
   - [used_argument_example_statement]: a unit whose first rebuild gives
     poison to an argument with a use (the parameter of the code that the
     call reaches has none) fails [dropped_unused], meets every other
     premise of [plain_analysis_within_read_dropped_statement], and passes
     [analysis_within_read] with no renaming.
     FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v states
     [plain_analysis_within_read_dropped_statement] and its six
     consequences where such an argument meets [poison_argument_ok] at
     its calls ([dropped_reached]), which that unit does.
   - [dropped_read_example_statement]: a unit whose first rebuild gives
     poison to an argument with no use, whose parameter has the usages of
     a read, meets every premise of [plain_read_usages_dropped_statement]
     and those that [plain_read_valued_statement] adds, gives the
     constants no any usage, and fails [read_usages_ok] and
     [analysis_within_read] with no renaming: with arguments given poison
     the constants are to have any usage, or the parameters that they
     reach no usages.
   - [plain_read_valued_dropped_statement]: [plain_read_valued_statement]
     with [dropped_unused] at every call of the unit in place of the
     arguments kept, where moreover the arguments of the unit with no use
     have no usages ([unused_args_no_usages]: the parameters that an
     argument given poison reaches are aliased to it, so that their
     usages would be its) and no call of the first rebuilt unit is of a
     constant ([callee_not_constant]).
   - [dropped_valued_examples_statement]: the unit of
     [dropped_argument_example_statement] meets these premises, and that
     of [dropped_read_example_statement] fails [unused_args_no_usages].

   A call made direct with [Auto]. The class does not let the first
   rebuild make a call of known arity direct with [Auto]
   ([call_kind_kept]): the traversal of the first rebuilt unit then gives
   the call the two fresh nodes of [add_apply], which no node of the unit
   stands for.
   - [auto_direct_example_statement]: a unit whose first rebuild makes its
     call direct (the callee an alias of the closure of the code) fails
     [analysis_within_read] with no renaming and passes it with the
     renaming that takes the two fresh nodes to the closure of the code
     and to the apply node of the call; it fails it where the first goes
     to the callee. *)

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
  FlambdaReaperUnboxingRefinesWithin9Spec.
Import ListNotations.

(* ======================================================================== *)
(* A parameter of kind [Region] given poison                                *)
(* ======================================================================== *)

(* The term binds the handler of the continuation 5, whose parameter [x17]
   is of kind [Region]; the handler reads the field 0 of [x17] into
   [x18], which nothing uses, and returns no value. The term then binds
   the empty block [x15] and applies 5 to it, with the flag [Auto]. The
   first rebuild keeps [x17] (of kind [Region]), drops the read (its
   variable has no source: the handler is [Invalid]) and the block, and
   gives the argument poison. *)
Module RegionParamExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition handler_of (kind : flambda_kind) : continuation_handler :=
  Handler [17] (make_handler_metadata [kind])
    (Let 18 Value
       (Prim (Unary (Block_load (Block_access_values None None Any_value)
                       Immutable 0)) [Var 17])
       (return_to 1 [])).

Definition unit_of (kind : flambda_kind) : expr :=
  Let_cont_non_recursive 5 (handler_of kind)
    (Let 15 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
       (Apply_cont {| ac_continuation := 5; ac_args := [Var 15];
                      ac_trap_action := None |})).

Definition unit_expr : expr := unit_of Region.

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

(* The same unit with a parameter of kind [Value]. *)
Definition value_expr : expr := unit_of Value.

Definition value_facts : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface value_expr.

Definition value_tables : FlambdaReaperGraphSpec.tables :=
  match compute_least no_local value_facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition value_facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface value_expr value_tables cannot_change
       true).

End RegionParamExample.

(* The unit meets every premise of [plain_read_usages_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v, and gives the constants no
   any usage ([plain_no_constants]). [x17] has no use and the usages
   [(x17, x17)] (the base of a read with no any usage); the first rebuilt
   unit aliases it to the constants, and the constants do not have its
   usages: for every renaming that [renaming_ok] allows, [read_usages_ok]
   fails, and [analysis_within_read] with it. The unit with a parameter of
   kind [Value] meets the same premises and passes [analysis_within_read]
   with no renaming. *)
Definition region_param_statement : Prop :=
  plain_no_constants Auto FlambdaReaperUnboxing.Examples.interface
    RegionParamExample.unit_expr RegionParamExample.tables
    RegionParamExample.cannot_change true
  ∧ (∀ r : list (node * node),
       renaming_ok r RegionParamExample.unit_expr = true ->
       read_usages_ok (fun _ => false) RegionParamExample.facts
         RegionParamExample.tables
         (rename_facts r RegionParamExample.facts1)
       = false
       ∧ analysis_within_read (fun _ => false) r RegionParamExample.facts1
           RegionParamExample.facts RegionParamExample.tables
         = false)
  ∧ plain_no_constants Auto FlambdaReaperUnboxing.Examples.interface
      RegionParamExample.value_expr RegionParamExample.value_tables
      RegionParamExample.cannot_change true
  ∧ analysis_within_read (fun _ => false) []
      RegionParamExample.value_facts1 RegionParamExample.value_facts
      RegionParamExample.value_tables
    = true.

(* ======================================================================== *)
(* The class with parameters of kinds of values                             *)
(* ======================================================================== *)

(* Every parameter of a handler of a term is of kind [Value] or
   [Naked_number] (a parameter with no kind in the metadata is of kind
   [Value]: [with_kinds]). *)
Fixpoint valued_params (e : expr) : bool :=
  match e with
  | Let _ _ _ body | Let_static _ body => valued_params body
  | Let_cont_non_recursive _ h body => valued_handler h && valued_params body
  | Let_cont_recursive handlers body =>
    forallb (fun '(_, h) => valued_handler h) handlers && valued_params body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => true
  end
with valued_handler (h : continuation_handler) : bool :=
  match h with
  | Handler params md body =>
    forallb (fun '(_, kind) => value_or_naked kind)
      (with_kinds params (hm_params_kinds md))
    && valued_params body
  end.

(* The same of the unit: of the term and of the body of each code. *)
Definition valued_unit (e : expr) : bool :=
  match e with
  | Let_static bindings body =>
    forallb
      (fun binding =>
         match binding with
         | Bind_code _ c => valued_params (code_body c)
         | Bind_deleted_code _ | Bind_symbol _ _ => true
         end)
      bindings
    && valued_params body
  | _ => valued_params e
  end.

(* The nodes of the returns of the witnesses of the unit (the return and
   exception nodes of code, and the partial applications of code of
   unknown arity) with no use have no usages. *)
Definition returns_unused_ok (F : facts) (T : tables) : bool :=
  forallb
    (fun '(_, relation, n) =>
       match relation with
       | Field_return_of_call _ =>
         s_has_usage (solution_of_tables T) n
         || forallb (fun '(x, _) => negb (node_eqb x n)) (t_usages T)
       | _ => true
       end)
    (f_constructor F).

(* The class passes [analysis_within_read] with no premise on the
   constants, where the parameters of handlers are of kinds of values and
   the nodes of the returns of the witnesses with no use have no usages. *)
Definition plain_read_valued_statement : Prop :=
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
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The statements [plain_rebuilt_first_flow3_refines_cc_statement] and the
   five other plain flow3 / never statements of
   FlambdaReaperUnboxingRefinesWithin8Spec.v with the premises of
   [plain_read_valued_statement] in place of the any usage of the
   constants. *)
Definition plain_valued_flow3_refines_cc_statement : Prop :=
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
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_valued_flow3_observably_local_statement : Prop :=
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
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_valued_flow3_refines_observably_statement : Prop :=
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
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_valued_never_refines_cc_statement : Prop :=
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
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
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

Definition plain_valued_never_observably_local_statement : Prop :=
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
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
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

Definition plain_valued_never_refines_observably_statement : Prop :=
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
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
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

(* The units of [plain_examples_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v meet the two premises of
   [plain_read_valued_statement] that it adds; the unit of
   [region_param_statement] does not have its parameters of handlers of
   kinds of values, and its variant with a parameter of kind [Value] meets
   both. *)
Definition valued_examples_statement : Prop :=
  (valued_unit UnrelatedParamExample.unit_expr = true
   ∧ returns_unused_ok UnrelatedParamExample.facts
       UnrelatedParamExample.tables = true)
  ∧ (valued_unit DeadReadExample.unit_expr = true
     ∧ returns_unused_ok DeadReadExample.facts DeadReadExample.tables = true)
  ∧ (valued_unit UnusedParamExample.unit_expr = true
     ∧ returns_unused_ok UnusedParamExample.facts UnusedParamExample.tables
       = true)
  ∧ (valued_unit ConstantsExample.unit_expr = true
     ∧ returns_unused_ok ConstantsExample.facts ConstantsExample.tables
       = true)
  ∧ (valued_unit TupledReadExample.unit_expr = true
     ∧ returns_unused_ok TupledReadExample.facts TupledReadExample.tables
       = true)
  ∧ valued_unit RegionParamExample.unit_expr = false
  ∧ valued_unit RegionParamExample.value_expr = true
  ∧ returns_unused_ok RegionParamExample.value_facts
      RegionParamExample.value_tables
    = true.

(* ======================================================================== *)
(* Arguments given poison                                                   *)
(* ======================================================================== *)

(* The arguments of a call that the mask of the rebuild drops
   ([rebuild_arguments]: [arguments_used_by_known_arity_call] or
   [arguments_used_by_unknown_arity_call] of the callee) are names with no
   use; a constant dropped stays as it is, and the arguments of a call of
   a constant are rewritten as names ([rewrite_simple]). *)
Definition dropped_unused (F : facts) (sol : solution) (ap : apply_expr)
    : bool :=
  match ap_callee ap with
  | Const _ => true
  | Var _ | Symbol _ =>
    forallb
      (fun '(keep, s) =>
         keep
         || match s with
            | Const _ => true
            | Var _ | Symbol _ => negb (s_has_usage sol (node_of_simple s))
            end)
      (combine
         (match ap_call_kind ap with
          | Direct _ | Indirect_known_arity _ =>
            arguments_used_by_known_arity_call F sol
              (node_of_simple (ap_callee ap)) (ap_args ap)
          | Indirect_unknown_arity =>
            arguments_used_by_unknown_arity_call F sol
              (node_of_simple (ap_callee ap)) (ap_args_arity ap)
          end)
         (ap_args ap))
  end.

(* [plain_read_usages_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v with the arguments that the
   mask of the rebuild drops given no use, at every call of the unit, in
   place of every argument kept at the calls of the first rebuilt unit:
   the arguments given poison meet [poison_argument_ok]. *)
Definition plain_read_usages_dropped_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = read_usages_ok (fun _ => false) (traverse_unit flag u e) T
            (rename_facts r
               (traverse_unit flag u
                  (first_rebuild flag u e T cannot_change
                     preserve_direct_calls))).

(* [plain_analysis_within_read_first_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v with the arguments that the
   mask drops given no use in place of every argument kept. *)
Definition plain_analysis_within_read_dropped_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The statements [plain_rebuilt_first_flow3_refines_cc_statement] and the
   five other plain flow3 / never statements of
   FlambdaReaperUnboxingRefinesWithin8Spec.v with the arguments that the
   mask drops given no use, at every call of the unit, in place of every
   argument kept at the calls of the first rebuilt unit. *)
Definition plain_dropped_flow3_refines_cc_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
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

Definition plain_dropped_flow3_observably_local_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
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

Definition plain_dropped_flow3_refines_observably_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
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

Definition plain_dropped_never_refines_cc_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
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

Definition plain_dropped_never_observably_local_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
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

Definition plain_dropped_never_refines_observably_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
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

(* The unit of [dropped_argument_example_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v, whose first rebuild gives
   the argument of its call poison, meets every premise of
   [plain_read_usages_dropped_statement]: the argument [x15] has no use;
   it gives the constants no any usage and passes [analysis_within_read]
   with no renaming, so that [read_usages_ok] holds there. *)
Definition dropped_example_statement : Prop :=
  plain_unit DroppedArgExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound DroppedArgExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) DroppedArgExample.cannot_change = true)
  ∧ plain_rebuild DroppedArgExample.facts
      (solution_of_tables DroppedArgExample.tables) true
      (should_preserve_of_flag Auto) DroppedArgExample.unit_expr
    = true
  ∧ unit_calls_ok
      (dropped_unused DroppedArgExample.facts
         (solution_of_tables DroppedArgExample.tables))
      DroppedArgExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) DroppedArgExample.facts
      DroppedArgExample.tables
  ∧ s_any_usage (solution_of_tables DroppedArgExample.tables)
      Node_all_constants
    = false
  ∧ read_usages_ok (fun _ => false) DroppedArgExample.facts
      DroppedArgExample.tables DroppedArgExample.facts1
    = true.

(* Code 20 returns its closure, and its parameter [x30] has no use. The
   unit binds the closure [x13] of the code and the empty block [x15],
   gives [x15] to [Opaque_identity] (so that it has a use), calls [x13]
   directly with [x15] and returns the result, with the flag [Auto]. The
   first rebuild gives the argument poison, though [x15] has a use. *)
Module UsedArgExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition unit_expr : expr :=
  Let_static [Bind_code 20 DroppedArgExample.code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 15 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
          (Let 17 Value (Prim (Unary (Opaque_identity Value)) [Var 15])
             (Apply {| ap_callee := Var 13; ap_call_kind := Direct 20;
                       ap_args := [Var 15];
                       ap_continuation := 1; ap_exn_continuation := 2;
                       ap_exn_extra_args := [];
                       ap_args_arity := [Singleton Value];
                       ap_return_arity := [Singleton Value] |})))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End UsedArgExample.

(* An argument with a use that the mask drops: the unit meets every
   premise of [plain_analysis_within_read_dropped_statement] but
   [dropped_unused], which fails at its call, and passes
   [analysis_within_read] with no renaming: the parameter of the code that
   the call reaches has no use, so that the argument given poison meets
   [poison_argument_ok]. *)
Definition used_argument_example_statement : Prop :=
  plain_unit UsedArgExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound UsedArgExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) UsedArgExample.cannot_change = true)
  ∧ plain_rebuild UsedArgExample.facts
      (solution_of_tables UsedArgExample.tables) true
      (should_preserve_of_flag Auto) UsedArgExample.unit_expr
    = true
  ∧ unit_calls_ok
      (dropped_unused UsedArgExample.facts
         (solution_of_tables UsedArgExample.tables))
      UsedArgExample.unit_expr
    = false
  ∧ least_solution (fun _ => false) UsedArgExample.facts
      UsedArgExample.tables
  ∧ s_any_usage (solution_of_tables UsedArgExample.tables)
      Node_all_constants
    = true
  ∧ analysis_within_read (fun _ => false) [] UsedArgExample.facts1
      UsedArgExample.facts UsedArgExample.tables
    = true.

(* Code 20 reads a field of its parameter [x30] into [x32], which nothing
   uses, and returns its closure; the unit is that of
   [dropped_argument_example_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v with this code. The first
   rebuild drops the read and gives the argument [x15] poison. *)
Module DroppedReadExample.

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
       (Let 15 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
          (Apply {| ap_callee := Var 13; ap_call_kind := Direct 20;
                    ap_args := [Var 15];
                    ap_continuation := 1; ap_exn_continuation := 2;
                    ap_exn_extra_args := [];
                    ap_args_arity := [Singleton Value];
                    ap_return_arity := [Singleton Value] |}))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

End DroppedReadExample.

(* An argument given poison to a parameter with usages: the unit meets
   every premise of [plain_read_usages_dropped_statement] and the two
   premises that [plain_read_valued_statement] adds, and gives the
   constants no any usage. The parameter node of code 20 has no use and
   the usages of [x30]; the first rebuilt unit gives the constants as the
   argument of the call that reaches it, so that with no renaming (that
   of the two runs here, which make the same nodes) it is in
   [read_unused], [read_usages_ok] fails, and [analysis_within_read] with
   it: where arguments are given poison, the statements with no premise on
   the constants need the any usage of the constants or no usages of the
   parameters that the arguments given poison reach. *)
Definition dropped_read_example_statement : Prop :=
  plain_unit DroppedReadExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound DroppedReadExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) DroppedReadExample.cannot_change = true)
  ∧ plain_rebuild DroppedReadExample.facts
      (solution_of_tables DroppedReadExample.tables) true
      (should_preserve_of_flag Auto) DroppedReadExample.unit_expr
    = true
  ∧ unit_calls_ok
      (dropped_unused DroppedReadExample.facts
         (solution_of_tables DroppedReadExample.tables))
      DroppedReadExample.unit_expr
    = true
  ∧ least_solution (fun _ => false) DroppedReadExample.facts
      DroppedReadExample.tables
  ∧ valued_unit DroppedReadExample.unit_expr = true
  ∧ returns_unused_ok DroppedReadExample.facts DroppedReadExample.tables
    = true
  ∧ s_any_usage (solution_of_tables DroppedReadExample.tables)
      Node_all_constants
    = false
  ∧ read_usages_ok (fun _ => false) DroppedReadExample.facts
      DroppedReadExample.tables DroppedReadExample.facts1
    = false
  ∧ analysis_within_read (fun _ => false) [] DroppedReadExample.facts1
      DroppedReadExample.facts DroppedReadExample.tables
    = false.

(* A call whose callee is not a constant. *)
Definition callee_not_constant (ap : apply_expr) : bool :=
  match ap_callee ap with
  | Const _ => false
  | Var _ | Symbol _ => true
  end.

(* The arguments of the unit with no use have no usages. *)
Definition unused_args_no_usages (F : facts) (T : tables) : bool :=
  forallb
    (fun '(s, _, _) =>
       s_has_usage (solution_of_tables T) s
       || forallb (fun '(x, _) => negb (node_eqb x s)) (t_usages T))
    (f_argument F).

(* [plain_read_valued_statement] with arguments given poison: the
   arguments that the mask of the rebuild drops have no use, at every call
   of the unit, the arguments with no use have no usages, and no call of
   the first rebuilt unit is of a constant. *)
Definition plain_read_valued_dropped_statement : Prop :=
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
      (dropped_unused (traverse_unit flag u e) (solution_of_tables T)) e
    = true ->
    unit_calls_ok callee_not_constant
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true ->
    unused_args_no_usages (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* The unit of [dropped_argument_example_statement] of
   FlambdaReaperUnboxingRefinesWithin9Spec.v meets the premises of
   [plain_read_valued_dropped_statement] (the others are in
   [dropped_example_statement]), and that of
   [dropped_read_example_statement] fails [unused_args_no_usages]. *)
Definition dropped_valued_examples_statement : Prop :=
  unit_calls_ok callee_not_constant DroppedArgExample.first = true
  ∧ valued_unit DroppedArgExample.unit_expr = true
  ∧ returns_unused_ok DroppedArgExample.facts DroppedArgExample.tables = true
  ∧ unused_args_no_usages DroppedArgExample.facts DroppedArgExample.tables
    = true
  ∧ unused_args_no_usages DroppedReadExample.facts DroppedReadExample.tables
    = false.

(* ======================================================================== *)
(* A call made direct with the flag Auto                                    *)
(* ======================================================================== *)

(* Code 20 returns its parameter [x30]. The unit binds the closure [x13] of
   the code, binds [x14] to [x13] and the empty block [x15], calls [x14]
   with [x15] as a call of known arity (not direct), and returns the
   result, with the flag [Auto]. The callee is known: the first rebuild
   makes the call direct ([rewrite_call_kind]), and the traversal of the
   first rebuilt unit gives the call the two fresh nodes of [add_apply]:
   the callee if it has any source (made node 12) and the call witness if
   the callee has any source (made node 13), with their aliases on any
   source and the facts of the apply dep, which alias the [my_closure] of
   the code (made node 5) to the first and the second to the witness of
   the code (made node 7). *)
Module AutoDirectExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 6 [Var 30]).

Definition call : apply_expr :=
  {| ap_callee := Var 14; ap_call_kind := Indirect_known_arity None;
     ap_args := [Var 15];
     ap_continuation := 1; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 14 Value (Simple (Var 13))
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Apply call)))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

Definition cannot_change : list node := [Node_code_id 20].

Definition first : expr :=
  first_rebuild Auto interface unit_expr tables cannot_change true.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first.

(* The two fresh nodes to the closure [x13] of the code and to the apply
   node of the call (made node 11), which the unit's tables alias to the
   [my_closure] of the code and to its witness. *)
Definition renaming : list (node * node) :=
  [(Node_made 12, Node_variable 13); (Node_made 13, Node_made 11)].

(* The first fresh node to the callee [x14] instead. *)
Definition callee_renaming : list (node * node) :=
  [(Node_made 12, Node_variable 14); (Node_made 13, Node_made 11)].

End AutoDirectExample.

(* The first rebuild makes the call direct, which the class does not
   allow with [Auto] ([call_kind_kept]): the unit is not of the class.
   The unit fails [analysis_within_read] with no renaming (the aliases of
   the apply dep name the fresh nodes, which the unit's facts do not), and
   passes it with [renaming], which takes the two fresh nodes to the
   closure of the code and to the apply node of the call: the callee has
   no any source, so that the aliases on any source ask nothing, and the
   unit's tables alias the [my_closure] of the code to its closure (the
   closure dep of [x13]) and the apply node to the witness of the code
   (through the code pointer of the callee). It fails it with
   [callee_renaming]: the tables do not alias the [my_closure] of the
   code to [x14]. *)
Definition auto_direct_example_statement : Prop :=
  plain_unit AutoDirectExample.unit_expr = true
  ∧ rewrite_call_kind AutoDirectExample.facts
      (solution_of_tables AutoDirectExample.tables) true [20%positive]
      AutoDirectExample.call
    = Direct 20%positive
  ∧ plain_rebuild AutoDirectExample.facts
      (solution_of_tables AutoDirectExample.tables) true
      (should_preserve_of_flag Auto) AutoDirectExample.unit_expr
    = false
  ∧ least_solution (fun _ => false) AutoDirectExample.facts
      AutoDirectExample.tables
  ∧ renaming_ok AutoDirectExample.renaming AutoDirectExample.unit_expr
    = true
  ∧ analysis_within_read (fun _ => false) [] AutoDirectExample.facts1
      AutoDirectExample.facts AutoDirectExample.tables
    = false
  ∧ analysis_within_read (fun _ => false) AutoDirectExample.renaming
      AutoDirectExample.facts1 AutoDirectExample.facts
      AutoDirectExample.tables
    = true
  ∧ analysis_within_read (fun _ => false) AutoDirectExample.callee_renaming
      AutoDirectExample.facts1 AutoDirectExample.facts
      AutoDirectExample.tables
    = false.

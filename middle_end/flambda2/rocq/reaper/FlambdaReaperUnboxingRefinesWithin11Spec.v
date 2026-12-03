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

(* The premise [returns_unused_ok] of the statements with parameters of
   kinds of values of FlambdaReaperUnboxingRefinesWithin10Spec.v (the
   nodes of the returns of the witnesses with no use have no usages),
   derived for the class in its least tables, so that
   [plain_read_valued_statement] and its six consequences hold without
   it; and a unit whose handler takes a region, well-kinded, which passes
   the check.

   This file is to be reviewed: [is_return_field], [is_return_node],
   [returns_isolated], [unread], [dead_read], [return_reads_ok], the
   examples and the statements. The proofs are in
   FlambdaReaperUnboxingRefinesWithin11Proofs.v,
   FlambdaReaperUnboxingRefinesWithin11IsolatedProofs.v and
   FlambdaReaperUnboxingRefinesWithin11ReadsProofs.v, which need no
   review.

   A node of a return of a witness (the from of a constructor at a field
   [Field_return_of_call]: the return and exception nodes of code, and
   the node of the partial application of code of unknown arity) has
   usages, in a least solution, only through an alias from a node that
   has them. Where the facts read no such node, alias nothing from it,
   give it to no call and hold it in no other field ([returns_isolated]),
   the only aliases from it are those that the rules derive from a read
   of a return of a call ([alias_constructor_usage] and
   [alias_accessor_source] of FlambdaReaperGraphSpec.closed), into the
   node that the call gives the result to: a parameter of its
   continuation, a node of the returns of the code that holds a call in
   tail position, the intermediate node of a call of unknown arity, or a
   fresh node. Each read of a return of a call is to be ([return_reads_ok])
   into a node with a use (whose alias would give the node of the return
   a use), into a node of a return of a witness (by induction on the
   derivation of the usages), into a node that no fact reads or aliases
   from ([unread]: it has no usages), or off a node that nothing reaches
   ([dead_read]): no alias into it but propagates on nodes with no use,
   no alias on any source into it, no parameter or constructor of it, and
   reads into it only off such nodes. The witness of a call in code with
   no use is such a node: the traversal aliases it from the node of the
   call only by a propagate on the code id; the first parameter of an
   exception handler in that code, given the exception of the call, has
   no use there and may be read, so that the read of the return of the
   call into it has none of the three other properties.
   - [returns_unused_of_reads_statement]: in least tables with no local
     field, [returns_isolated] and [return_reads_ok] give
     [returns_unused_ok].
   - [plain_returns_isolated_statement]: the traversal of every unit of
     the plain class of FlambdaReaperUnboxingRefinesWithin4Spec.v, with
     every flag, passes [returns_isolated]: the code is prepared first,
     the nodes of the returns are made apart from the other nodes of the
     code deps, and no later step puts them where [returns_isolated]
     looks.
   - [plain_read_reads_statement]: [plain_read_valued_statement] of
     FlambdaReaperUnboxingRefinesWithin10Spec.v with [returns_isolated]
     and [return_reads_ok] in place of [returns_unused_ok].
   - [plain_returns_unused_statement]: every unit of the plain class with
     [valued_unit], in its least tables, meets [returns_unused_ok]. The
     reads of the returns of the calls are into the parameters of the
     continuations of the calls, which the class keeps (they have a use,
     or are the first of an exception handler, which has any usage or the
     use of the code that holds it), the returns of the code, nodes with
     any usage, the intermediate nodes of calls of unknown arity (kept
     alive by the read of the code id of the next witness), or a fresh
     node with no other fact; the witnesses of the calls made in code with
     no use, and the intermediate nodes of those calls, are reached by
     nothing (a set of nodes that nothing reaches stands for [dead_read]).
   - [plain_read_valued_least_statement]: [plain_read_valued_statement]
     without [returns_unused_ok]; [plain_least_flow3_refines_cc_statement]
     and the five other [plain_least_*] flow3 / never statements: the six
     [plain_valued_*] statements of
     FlambdaReaperUnboxingRefinesWithin10Spec.v without it.
   - [reads_examples_statement]: the units of [valued_examples_statement]
     of FlambdaReaperUnboxingRefinesWithin10Spec.v meet both tests.
   - [dead_call_example_statement] ([DeadCallExample]): a unit of the
     class with [valued_unit] whose code 21, which nothing calls, calls
     code 20 with an exception handler whose first parameter [x40] is
     read into a variable with no use. [x40] has no use and the usage
     [(x40, x40)]; the read of the exception of the call into [x40] is
     off the witness of the call, which [dead_read] accepts; the unit
     meets both tests and [returns_unused_ok], and the exception node of
     code 20 has no use and no usages.
   - [region_kinded_example_statement] ([RegionKindedExample]): the unit
     of [region_param_statement] of
     FlambdaReaperUnboxingRefinesWithin10Spec.v is not well-kinded
     ([well_kinded_unit] of FlambdaWellKindedSpec.v); its variant whose
     handler takes a region, begun by the term, and ends it, is
     well-kinded, of the class with no any usage of the constants, fails
     [valued_unit], and passes [analysis_within_read] with no renaming:
     the rebuild keeps the parameter and its argument, a region.
   FlambdaReaperUnboxingRefinesWithin12Spec.v states
   [plain_read_valued_least_statement] and its six consequences with, in
   place of [valued_unit], the premise that the parameters of handlers of
   kind [Region] or [Rec_info] have no usages in the tables, and
   FlambdaReaperUnboxingRefinesWithin12KindsSpec.v with a check of the
   kinds of the term from which that premise follows. *)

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
  FlambdaReaperUnboxingRefinesWithin10Spec.
Import ListNotations.

(* ======================================================================== *)
(* The two tests                                                            *)
(* ======================================================================== *)

Definition is_return_field (f : field) : bool :=
  match f with
  | Field_return_of_call _ => true
  | _ => false
  end.

(* [n] is a node of a return of a witness: the from of a constructor at a
   field [Field_return_of_call]. *)
Definition is_return_node (F : facts) (n : node) : bool :=
  existsb (fun '(_, f, m) => is_return_field f && node_eqb m n)
    (f_constructor F).

(* No fact reads a node of a return of a witness, aliases anything from
   it, gives it to a call or calls it, or holds it in a field other than
   one of a return. *)
Definition returns_isolated (F : facts) : bool :=
  forallb (fun '(_, _, b) => negb (is_return_node F b)) (f_accessor F)
  && forallb
       (fun '(from, _, b) => negb (is_return_node F from || is_return_node F b))
       (f_argument F)
  && forallb (fun '(_, from) => negb (is_return_node F from)) (f_alias F)
  && forallb (fun '(_, _, from) => negb (is_return_node F from))
       (f_propagate F)
  && forallb (fun '(_, _, from) => negb (is_return_node F from))
       (f_alias_if_any_source F)
  && forallb
       (fun '(_, f, from) => is_return_field f || negb (is_return_node F from))
       (f_constructor F).

(* No fact reads [x], aliases anything from it, gives it to a call or
   calls it, or holds it in a field. *)
Definition unread (F : facts) (x : node) : bool :=
  forallb (fun '(_, _, b) => negb (node_eqb b x)) (f_accessor F)
  && forallb (fun '(from, _, b) => negb (node_eqb from x || node_eqb b x))
       (f_argument F)
  && forallb (fun '(_, from) => negb (node_eqb from x)) (f_alias F)
  && forallb (fun '(_, _, from) => negb (node_eqb from x)) (f_propagate F)
  && forallb (fun '(_, _, from) => negb (node_eqb from x))
       (f_alias_if_any_source F)
  && forallb (fun '(_, _, from) => negb (node_eqb from x))
       (f_constructor F).

(* Nothing reaches [w]: no alias into it but propagates on nodes with no
   use, no alias on any source into it, no parameter of it or into it, no
   constructor of it, and reads into it only off nodes that nothing
   reaches, within [fuel] reads. *)
Fixpoint dead_read (fuel : nat) (F : facts) (sol : solution) (w : node)
    : bool :=
  match fuel with
  | O => false
  | S fuel =>
    forallb (fun '(to_, _) => negb (node_eqb to_ w)) (f_alias F)
    && forallb
         (fun '(c, to_, _) => negb (node_eqb to_ w) || negb (s_has_usage sol c))
         (f_propagate F)
    && forallb (fun '(_, to_, _) => negb (node_eqb to_ w))
         (f_alias_if_any_source F)
    && forallb (fun '(b, _, to_) => negb (node_eqb to_ w || node_eqb b w))
         (f_parameter F)
    && forallb (fun '(b, _, _) => negb (node_eqb b w)) (f_constructor F)
    && forallb
         (fun '(to_, _, b) =>
            if node_eqb to_ w then dead_read fuel F sol b else true)
         (f_accessor F)
  end.

(* Each read of a return of a call is into a node with a use, into a node
   of a return of a witness, or into a node that [unread] accepts, or is
   off a node that nothing reaches. *)
Definition return_reads_ok (F : facts) (T : tables) : bool :=
  let sol := solution_of_tables T in
  forallb
    (fun '(to_, f, w) =>
       if is_return_field f
       then
         s_has_usage sol to_ || is_return_node F to_ || unread F to_
         || dead_read (S (length (f_accessor F))) F sol w
       else true)
    (f_accessor F).

(* In least tables with no local field, the two tests give
   [returns_unused_ok]. *)
Definition returns_unused_of_reads_statement : Prop :=
  ∀ (F : facts) (T : tables),
    least_solution (fun _ => false) F T ->
    returns_isolated F = true ->
    return_reads_ok F T = true ->
    returns_unused_ok F T = true.

(* The traversal of every unit of the plain class, with every flag, passes
   [returns_isolated]. *)
Definition plain_returns_isolated_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr),
    plain_unit e = true ->
    returns_isolated (traverse_unit flag u e) = true.

(* ======================================================================== *)
(* The class with the two tests                                             *)
(* ======================================================================== *)

(* [plain_read_valued_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v with [returns_isolated] and
   [return_reads_ok] in place of [returns_unused_ok]. *)
Definition plain_read_reads_statement : Prop :=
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
    returns_isolated (traverse_unit flag u e) = true ->
    return_reads_ok (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* ======================================================================== *)
(* The premise derived                                                      *)
(* ======================================================================== *)

(* Every unit of the plain class whose parameters of handlers are of kinds
   of values, in its least tables, meets [returns_unused_ok]. *)
Definition plain_returns_unused_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (preserve_direct_calls : bool),
    plain_unit e = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    valued_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true.

(* [plain_read_valued_statement] and its six consequences of
   FlambdaReaperUnboxingRefinesWithin10Spec.v without [returns_unused_ok]. *)
Definition plain_read_valued_least_statement : Prop :=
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
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

Definition plain_least_flow3_refines_cc_statement : Prop :=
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
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_least_flow3_observably_local_statement : Prop :=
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
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_least_flow3_refines_observably_statement : Prop :=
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
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_least_never_refines_cc_statement : Prop :=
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

Definition plain_least_never_observably_local_statement : Prop :=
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

Definition plain_least_never_refines_observably_statement : Prop :=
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

(* The units of [valued_examples_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v meet both tests. *)
Definition reads_examples_statement : Prop :=
  (returns_isolated UnrelatedParamExample.facts = true
   ∧ return_reads_ok UnrelatedParamExample.facts UnrelatedParamExample.tables
     = true)
  ∧ (returns_isolated DeadReadExample.facts = true
     ∧ return_reads_ok DeadReadExample.facts DeadReadExample.tables = true)
  ∧ (returns_isolated UnusedParamExample.facts = true
     ∧ return_reads_ok UnusedParamExample.facts UnusedParamExample.tables
       = true)
  ∧ (returns_isolated ConstantsExample.facts = true
     ∧ return_reads_ok ConstantsExample.facts ConstantsExample.tables = true)
  ∧ (returns_isolated TupledReadExample.facts = true
     ∧ return_reads_ok TupledReadExample.facts TupledReadExample.tables
       = true)
  ∧ returns_isolated RegionParamExample.value_facts = true
  ∧ return_reads_ok RegionParamExample.value_facts
      RegionParamExample.value_tables
    = true.

(* Code 20 returns its parameter. Code 21, which nothing calls, binds the
   closure [x34] of code 20 and the exception handler 9, whose first
   parameter [x40] is read into [x41], which nothing uses, and calls
   [x34] with the exception continuation 9. The term returns an empty
   block. *)
Module DeadCallExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 6 [Var 30]).

Definition code21 : code :=
  Code [32] 33 8 10 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 34 Value (Closure_of_set 50 [(50, 20)] [])
       (Let_cont_non_recursive 9
          (Handler [40] (make_exn_handler_metadata [Value])
             (Let 41 Value
                (Prim (Unary (Block_load
                                (Block_access_values None None Any_value)
                                Immutable 0)) [Var 40])
                (return_to 8 [Var 32])))
          (Apply {| ap_callee := Var 34; ap_call_kind := Direct 20;
                    ap_args := [Var 32];
                    ap_continuation := 8; ap_exn_continuation := 9;
                    ap_exn_extra_args := [];
                    ap_args_arity := [Singleton Value];
                    ap_return_arity := [Singleton Value] |}))).

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20; Bind_code 21 code21]
    (Let 15 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
       (return_to 1 [Var 15])).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

End DeadCallExample.

(* The unit is of the class with [valued_unit], in its least tables; code
   21 has no use; [x40] has no use and the usage [(x40, x40)]; the facts
   read the exception of the call into [x40] off the witness of the call
   ([Node_made 15]), which [dead_read] accepts; the exception node of
   code 20 ([Node_made 4], the from of a constructor at the field
   [Field_return_of_call Exn]) has no use and no usages; and the unit
   meets both tests and [returns_unused_ok]. *)
Definition dead_call_example_statement : Prop :=
  let F := DeadCallExample.facts in
  let T := DeadCallExample.tables in
  let sol := solution_of_tables T in
  let x40 := Node_variable 40%positive in
  plain_unit DeadCallExample.unit_expr = true
  ∧ valued_unit DeadCallExample.unit_expr = true
  ∧ least_solution (fun _ => false) F T
  ∧ s_has_usage sol (Node_code_id 21%positive) = false
  ∧ s_has_usage sol x40 = false
  ∧ s_usages sol x40 x40 = true
  ∧ inb node_field_node_eq_dec (x40, Field_return_of_call Exn, Node_made 15)
      (f_accessor F)
    = true
  ∧ is_return_node F x40 = false
  ∧ unread F x40 = false
  ∧ dead_read (S (length (f_accessor F))) F sol (Node_made 15) = true
  ∧ is_return_node F (Node_made 4) = true
  ∧ s_has_usage sol (Node_made 4) = false
  ∧ forallb (fun '(x, _) => negb (node_eqb x (Node_made 4))) (t_usages T)
    = true
  ∧ returns_isolated F = true
  ∧ return_reads_ok F T = true
  ∧ returns_unused_ok F T = true.

(* ======================================================================== *)
(* A parameter of kind [Region] given a region                              *)
(* ======================================================================== *)

(* The unit of [region_param_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v made well-kinded: the
   handler of the continuation 5 has the parameter [x17] of kind [Region],
   ends the region [x17] into [x18] and returns [x18]; the term begins a
   region [x15] and applies 5 to it, with the flag [Auto]. *)
Module RegionKindedExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition handler : continuation_handler :=
  Handler [17] (make_handler_metadata [Region])
    (Let 18 Value (Prim (Region_primitive End_region) [Var 17])
       (return_to 1 [Var 18])).

Definition unit_expr : expr :=
  Let_cont_non_recursive 5 handler
    (Let 15 Region (Prim (Region_primitive Begin_region) [])
       (Apply_cont {| ac_continuation := 5; ac_args := [Var 15];
                      ac_trap_action := None |})).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match compute_least no_local facts 40 with
  | Some T => T
  | None => empty_tables
  end.

Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables [] true).

End RegionKindedExample.

(* The unit of [region_param_statement] is not well-kinded (the argument
   of the parameter of kind [Region] is a block). The well-kinded variant
   is of the class with no any usage of the constants
   ([plain_no_constants] of FlambdaReaperUnboxingRefinesWithin9Spec.v),
   fails [valued_unit], and passes [analysis_within_read] with no
   renaming: the first rebuild keeps [x17] and its argument, a region,
   which it never gives poison. *)
Definition region_kinded_example_statement : Prop :=
  let i := FlambdaReaperUnboxing.Examples.interface in
  well_kinded_unit [] (unit_return i) (unit_exn i)
    RegionParamExample.unit_expr = false
  ∧ well_kinded_unit [] (unit_return i) (unit_exn i)
      RegionKindedExample.unit_expr = true
  ∧ valued_unit RegionKindedExample.unit_expr = false
  ∧ plain_no_constants Auto i RegionKindedExample.unit_expr
      RegionKindedExample.tables [] true
  ∧ returns_unused_ok RegionKindedExample.facts RegionKindedExample.tables
    = true
  ∧ analysis_within_read (fun _ => false) [] RegionKindedExample.facts1
      RegionKindedExample.facts RegionKindedExample.tables
    = true.

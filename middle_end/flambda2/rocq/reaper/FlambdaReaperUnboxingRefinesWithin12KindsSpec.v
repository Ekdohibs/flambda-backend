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

(* The premise [nonvalue_unused_ok] of
   FlambdaReaperUnboxingRefinesWithin12Spec.v (the parameters of handlers
   of kind [Region] or [Rec_info] have no usages in the tables) derived in
   the least tables of a unit of the plain class from a check of the
   kinds of the term, [kinded_unit], so that the statements of the class
   hold with that check in place of [valued_unit].

   This file is to be reviewed: [nv_node], [nv_simple], [nonvalue_vars],
   [unit_nonvalue_vars], [nonvalue_isolated], [kinded_named],
   [args_to_params], [kinded_apply_cont], [kinded_apply], [handler_vars],
   [kinded_expr], [kinded_unit], the examples and the statements. The
   proofs are in FlambdaReaperUnboxingRefinesWithin12KindsProofs.v and
   FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs.v, which need
   no review.

   A node has usages, in a least solution, where a fact reads it or gives
   it to a call, or where it is aliased into a node that has some (the
   rules of FlambdaReaperGraphSpec.closed: [usages_accessor],
   [usages_argument], [usages_alias]). [nonvalue_isolated NV F]: no fact
   of [F] reads a variable of [NV], gives it to a call, holds it in a
   field or aliases it on any source, and an alias or a propagate from a
   variable of [NV] is into a variable of [NV]. Then no rule derives an
   alias from a variable of [NV] into a node out of [NV], and the
   variables of [NV] have no usages.
   - [unit_nonvalue_vars e]: the variables that the unit binds at kind
     [Region] or [Rec_info], by a [Let] or as parameters of handlers, in
     its term and in the bodies of its code.
   - [nonvalue_unused_of_isolated_statement]: in least tables with no
     local field, [nonvalue_isolated] of these variables gives
     [nonvalue_unused_ok].

   The check of the kinds. [kinded_unit e] reads the term with the
   variables of [unit_nonvalue_vars e] as those of kind [Region] or
   [Rec_info] ([NV]), and the parameters of the handlers in scope; it
   checks:
   - a variable of [NV] is an argument of no primitive but those of
     regions ([Region_primitive]), and is no callee and no argument of a
     call, held in no value slot and projected from by nothing: these
     take values;
   - the closures that a [Let] binds, and the closures of a set that the
     traversal reads off the projections that follow it
     ([set_closures]), are not in [NV]: they are values;
   - a [Let] of a variable of [NV] ([Simple]) binds a variable of [NV];
     an [Apply_cont], an arm of a [Switch], and the extra arguments of the
     exception continuation of a call give a variable of [NV] only to a
     parameter of [NV] of a handler in scope.
   What the compiler gives the reaper meets it where its names keep one
   kind each (a variable of Flambda 2 has its kind, [Variable.kind]): a
   [Let] and an [Apply_cont] bind names at the kinds of what they are
   given (the compiler fails otherwise, as
   FlambdaWellKindedSpec.v lists); Simplify, whose output the reaper
   reads, makes [Invalid] a primitive given an argument of another kind
   than it takes ([Simplify_primitive.arg_kind_mismatch]), and a call
   whose callee is not of kind [Value] ([Provers.wrong_kind]); the
   arguments of a call and the value slots of a closure are of the kinds
   of its arity and of its slots, which are kinds of values (the region a
   function allocates in is its own, which nothing passes when the
   program runs, and which the model does not have); the return and
   exception continuations of the unit and of code take values.
   The variables of regions of the model are given only to the
   primitives of regions ([Begin_region] and [Begin_try_region] bind
   them, [End_region] and [End_try_region] end them, and
   [Local_allocation] names the region of an allocation).
   - [plain_nonvalue_isolated_statement]: the traversal of every unit of
     the plain class with [kinded_unit], with every flag, passes
     [nonvalue_isolated] of [unit_nonvalue_vars].
   - [plain_kinded_nonvalue_statement]: every unit of the plain class
     with [kinded_unit], in its least tables, meets
     [nonvalue_unused_ok].
   - [plain_returns_unused_kinded_statement]: such a unit meets
     [returns_unused_ok] of FlambdaReaperUnboxingRefinesWithin10Spec.v.
   - [plain_read_kinded_least_statement] and the six [plain_kinded_*]
     flow3 / never statements: the seven statements of
     FlambdaReaperUnboxingRefinesWithin11Spec.v with no premise on the
     constants ([plain_read_valued_least_statement] and the six
     [plain_least_*]) with [kinded_unit] in place of [valued_unit].
   - [plain_read_kinded_poisoned_statement]:
     [plain_read_nonvalue_poisoned_statement] of
     FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v (arguments with a use
     that the mask drops, with no premise on the constants) with
     [kinded_unit] in place of [nonvalue_unused_ok].
   - [kinded_examples_statement]: the unit of [region_param_statement]
     of FlambdaReaperUnboxingRefinesWithin10Spec.v, which reads a block
     off its parameter of kind [Region], fails [kinded_unit]; the
     well-kinded unit of [region_kinded_example_statement] of
     FlambdaReaperUnboxingRefinesWithin11Spec.v meets it; so do the five
     units of [valued_examples_statement] of
     FlambdaReaperUnboxingRefinesWithin10Spec.v and the variant of the
     unit of [region_param_statement] with a parameter of kind [Value],
     which bind nothing of kind [Region] or [Rec_info]. A unit with
     [valued_unit] may still give a region that a [Let] binds to a call,
     and so fail [kinded_unit]: the statements with [kinded_unit] do not
     replace those with [valued_unit], and those with
     [nonvalue_unused_ok] of FlambdaReaperUnboxingRefinesWithin12Spec.v
     hold of both ([valued_nonvalue_statement] there,
     [plain_kinded_nonvalue_statement] here). *)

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
  FlambdaReaperUnboxingRefinesWithin11Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12ArgsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The variables of kind [Region] or [Rec_info]                             *)
(* ======================================================================== *)

(* A node of a variable of [NV]. *)
Definition nv_node (NV : list variable) (n : node) : bool :=
  match n with
  | Node_variable x => among x NV
  | _ => false
  end.

(* A [Simple] of a variable of [NV]. *)
Definition nv_simple (NV : list variable) (s : simple) : bool :=
  match s with
  | Var x => among x NV
  | Symbol _ | Const _ => false
  end.

(* The variables that a term binds at kind [Region] or [Rec_info], by a
   [Let] or as parameters of handlers (with the kinds that [with_kinds]
   reads off the metadata). *)
Fixpoint nonvalue_vars (e : expr) : list variable :=
  match e with
  | Let x kind _ body =>
    (if value_or_naked kind then [] else [x]) ++ nonvalue_vars body
  | Let_static _ body => nonvalue_vars body
  | Let_cont_non_recursive _ h body =>
    nonvalue_handler_vars h ++ nonvalue_vars body
  | Let_cont_recursive handlers body =>
    flat_map (fun '(_, h) => nonvalue_handler_vars h) handlers
    ++ nonvalue_vars body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => []
  end
with nonvalue_handler_vars (h : continuation_handler) : list variable :=
  match h with
  | Handler params md body =>
    map fst
      (filter (fun '(_, kind) => negb (value_or_naked kind))
         (with_kinds params (hm_params_kinds md)))
    ++ nonvalue_vars body
  end.

(* The same of the unit: of the term and of the body of each code. *)
Definition unit_nonvalue_vars (e : expr) : list variable :=
  match e with
  | Let_static bindings body =>
    flat_map
      (fun binding =>
         match binding with
         | Bind_code _ c => nonvalue_vars (code_body c)
         | Bind_deleted_code _ | Bind_symbol _ _ => []
         end)
      bindings
    ++ nonvalue_vars body
  | _ => nonvalue_vars e
  end.

(* No fact reads a node of [NV], gives it to a call, holds it in a field
   or aliases it on any source; an alias or a propagate from a node of
   [NV] is into a node of [NV]. *)
Definition nonvalue_isolated (NV : list variable) (F : facts) : bool :=
  forallb (fun '(_, _, b) => negb (nv_node NV b)) (f_accessor F)
  && forallb (fun '(from, _, b) => negb (nv_node NV from || nv_node NV b))
       (f_argument F)
  && forallb (fun '(to_, from) => negb (nv_node NV from) || nv_node NV to_)
       (f_alias F)
  && forallb (fun '(_, to_, from) => negb (nv_node NV from) || nv_node NV to_)
       (f_propagate F)
  && forallb (fun '(_, _, from) => negb (nv_node NV from))
       (f_alias_if_any_source F)
  && forallb (fun '(_, _, from) => negb (nv_node NV from))
       (f_constructor F).

(* In least tables with no local field, the variables that the unit binds
   at kind [Region] or [Rec_info], where the facts isolate them, have no
   usages: [nonvalue_unused_ok]. *)
Definition nonvalue_unused_of_isolated_statement : Prop :=
  ∀ (F : facts) (T : tables) (e : expr),
    least_solution (fun _ => false) F T ->
    nonvalue_isolated (unit_nonvalue_vars e) F = true ->
    nonvalue_unused_ok T e = true.

(* ======================================================================== *)
(* The check of the kinds                                                   *)
(* ======================================================================== *)

Section Kinded.

Variable NV : list variable.

(* The defining expression of a [Let] of [x]. *)
Definition kinded_named (x : variable) (d : named) : bool :=
  match d with
  | Simple s => negb (nv_simple NV s) || among x NV
  | Prim (Region_primitive _) _ => true
  | Prim _ args => forallb (fun s => negb (nv_simple NV s)) args
  | Set_of_closures _ value_slots | Closure_of_set _ _ value_slots =>
    negb (among x NV)
    && forallb (fun '(_, s) => negb (nv_simple NV s)) value_slots
  | Project_value_slot _ closure | Project_value_slot_from _ _ closure
  | Project_function_slot _ _ closure =>
    negb (nv_simple NV closure)
  end.

(* An argument of [NV] goes to a parameter of [NV]. *)
Definition args_to_params (params : list variable) (args : list simple)
    : bool :=
  forallb (fun '(p, s) => negb (nv_simple NV s) || among p NV)
    (combine params args).

(* The arguments of an [Apply_cont], with the parameters of the handlers
   in scope ([conts]): to a continuation that is not one of them, no
   argument of [NV]. *)
Definition kinded_apply_cont (conts : finite_map (list variable))
    (ac : apply_cont) : bool :=
  match lookup (ac_continuation ac) conts with
  | Some params => args_to_params params (ac_args ac)
  | None => forallb (fun s => negb (nv_simple NV s)) (ac_args ac)
  end.

(* The callee and the arguments of a call are not of [NV]; the extra
   arguments of its exception continuation go to its parameters after the
   first. *)
Definition kinded_apply (conts : finite_map (list variable))
    (ap : apply_expr) : bool :=
  negb (nv_simple NV (ap_callee ap))
  && forallb (fun s => negb (nv_simple NV s)) (ap_args ap)
  && match lookup (ap_exn_continuation ap) conts with
     | Some (_ :: params) => args_to_params params (exn_extra_simples ap)
     | _ => forallb (fun s => negb (nv_simple NV s)) (exn_extra_simples ap)
     end.

Definition handler_vars (h : continuation_handler) : list variable :=
  match h with Handler params _ _ => params end.

Fixpoint kinded_expr (conts : finite_map (list variable)) (e : expr) : bool :=
  match e with
  | Let x _ d body => kinded_named x d && kinded_expr conts body
  | Let_static _ body => kinded_expr conts body
  | Let_cont_non_recursive k h body =>
    kinded_handler conts h
    && kinded_expr ((k, handler_vars h) :: conts) body
  | Let_cont_recursive handlers body =>
    let conts' :=
      map (fun '(k, h) => (k, handler_vars h)) handlers ++ conts in
    forallb (fun '(_, h) => kinded_handler conts' h) handlers
    && kinded_expr conts' body
  | Apply ap => kinded_apply conts ap
  | Apply_cont ac => kinded_apply_cont conts ac
  | Switch _ arms => forallb (fun '(_, ac) => kinded_apply_cont conts ac) arms
  | Invalid => true
  end
with kinded_handler (conts : finite_map (list variable))
    (h : continuation_handler) : bool :=
  match h with
  | Handler _ _ body => kinded_expr conts body
  end.

End Kinded.

(* The check of a unit, with the variables it binds at kind [Region] or
   [Rec_info]: of the closures of sets that projections bind, of the term
   and of the body of each code, with no handler in scope. *)
Definition kinded_unit (e : expr) : bool :=
  let NV := unit_nonvalue_vars e in
  forallb (fun '(_, l) => forallb (fun '(_, y) => negb (among y NV)) l)
    (set_closures e)
  && match e with
     | Let_static bindings body =>
       forallb
         (fun binding =>
            match binding with
            | Bind_code _ c => kinded_expr NV [] (code_body c)
            | Bind_deleted_code _ | Bind_symbol _ _ => true
            end)
         bindings
       && kinded_expr NV [] body
     | _ => kinded_expr NV [] e
     end.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The traversal of every unit of the plain class with [kinded_unit], with
   every flag, isolates the variables of kind [Region] or [Rec_info]. *)
Definition plain_nonvalue_isolated_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr),
    plain_unit e = true ->
    kinded_unit e = true ->
    nonvalue_isolated (unit_nonvalue_vars e) (traverse_unit flag u e) = true.

(* Every unit of the plain class with [kinded_unit], in its least tables,
   meets [nonvalue_unused_ok]. *)
Definition plain_kinded_nonvalue_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables),
    plain_unit e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    kinded_unit e = true ->
    nonvalue_unused_ok T e = true.

(* [plain_returns_unused_statement] of
   FlambdaReaperUnboxingRefinesWithin11Spec.v with [kinded_unit] in place
   of [valued_unit]. *)
Definition plain_returns_unused_kinded_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (preserve_direct_calls : bool),
    plain_unit e = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    kinded_unit e = true ->
    returns_unused_ok (traverse_unit flag u e) T = true.

(* [plain_read_valued_least_statement] and its six consequences of
   FlambdaReaperUnboxingRefinesWithin11Spec.v with [kinded_unit] in place
   of [valued_unit]. *)
Definition plain_read_kinded_least_statement : Prop :=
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
    kinded_unit e = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

Definition plain_kinded_flow3_refines_cc_statement : Prop :=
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
    kinded_unit e = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_kinded_flow3_observably_local_statement : Prop :=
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
    kinded_unit e = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_kinded_flow3_refines_observably_statement : Prop :=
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
    kinded_unit e = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition plain_kinded_never_refines_cc_statement : Prop :=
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
    kinded_unit e = true ->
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

Definition plain_kinded_never_observably_local_statement : Prop :=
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
    kinded_unit e = true ->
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

Definition plain_kinded_never_refines_observably_statement : Prop :=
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
    kinded_unit e = true ->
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


(* [plain_read_nonvalue_poisoned_statement] of
   FlambdaReaperUnboxingRefinesWithin12ArgsSpec.v with [kinded_unit] in
   place of [nonvalue_unused_ok]. *)
Definition plain_read_kinded_poisoned_statement : Prop :=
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
    kinded_unit e = true ->
    unused_args_no_usages (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

(* The unit of [region_param_statement] fails [kinded_unit] (it reads a
   block off [x17], of kind [Region]); the unit of
   [region_kinded_example_statement] meets it, and with the premises of
   [plain_no_constants] of FlambdaReaperUnboxingRefinesWithin9Spec.v, every
   premise of [plain_read_kinded_least_statement]; the five units of
   [valued_examples_statement] of
   FlambdaReaperUnboxingRefinesWithin10Spec.v and the variant of the unit
   of [region_param_statement] with a parameter of kind [Value] meet
   it. *)
Definition kinded_examples_statement : Prop :=
  let i := FlambdaReaperUnboxing.Examples.interface in
  kinded_unit RegionParamExample.unit_expr = false
  ∧ kinded_unit RegionKindedExample.unit_expr = true
  ∧ plain_no_constants Auto i RegionKindedExample.unit_expr
      RegionKindedExample.tables [] true
  ∧ kinded_unit UnrelatedParamExample.unit_expr = true
  ∧ kinded_unit DeadReadExample.unit_expr = true
  ∧ kinded_unit UnusedParamExample.unit_expr = true
  ∧ kinded_unit ConstantsExample.unit_expr = true
  ∧ kinded_unit TupledReadExample.unit_expr = true
  ∧ kinded_unit RegionParamExample.value_expr = true.

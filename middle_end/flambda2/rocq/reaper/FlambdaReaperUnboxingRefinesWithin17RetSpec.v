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

(* The class of FlambdaReaperUnboxingRefinesWithin17CcSpec.v with code
   whose last results the first rebuild deletes, besides its last
   parameters.

   This file is to be reviewed: the checks ([kept_then_dropped],
   [masks_decisions], [ret_call_ok], [ret_rebuild_expr], [ret_rebuild],
   [ret_code_ok], [ret_call_args_ok]), the statements and the example.
   The proofs are in FlambdaReaperUnboxingRefinesWithin17RetProofs.v,
   with FlambdaReaperUnboxingRefinesWithin17RetSimProofs.v and
   FlambdaReaperUnboxingRefinesWithin17RetIndProofs.v, which need no
   review.

   The first rebuild rebuilds the body of code that changes its calling
   convention with its return continuation masked by the results it
   keeps, and a call of such code returns to a wrapper unless its
   continuation keeps exactly the results the code keeps. The checks ask
   of each code ([ret_code_ok]) what
   FlambdaReaperUnboxingRefinesWithin17CcSpec.trailing_code_ok asks,
   with its decisions of the results kept then deleted (in place of all
   kept), and its return continuation other than its exception
   continuation; of the bodies ([ret_rebuild]: [ret_rebuild_expr], the
   check [plain_rebuild_expr] of
   FlambdaReaperUnboxingRefinesWithin4Spec.v with the return
   continuation of code that changes masked as the first rebuild masks
   it) that a call of code that keeps its calling convention return to
   continuations that keep what it gives them, and a call of code that
   changes it return to a continuation that keeps exactly the results the
   code keeps, its first parameters ([ret_call_ok]); of the calls of code
   that changes ([ret_call_args_ok]) what
   FlambdaReaperUnboxingRefinesWithin17CcSpec.trailing_call_ok asks,
   with as many decisions of the results as results.

   - [ret_trailing_analysis_within_statement] and
     [ret_trailing_ret_wk_refines_observably_statement]:
     [cc_trailing_analysis_within_statement] and
     [cc_trailing_ret_wk_refines_observably_statement] of
     FlambdaReaperUnboxingRefinesWithin17CcSpec.v with these checks.
   - [ret_result_example_statement]: a unit whose code 20 has its second
     parameter and its second result deleted, the caller using the first
     result only, meets the checks with no code in [cannot_change] and
     refines its rebuilt unit up to observation by
     [ret_trailing_ret_wk_refines_observably_statement]. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaWellKindedSpec FlambdaRenameApartSpec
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
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin16Spec
  FlambdaReaperUnboxingRefinesWithin17CcSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The checks                                                               *)
(* ======================================================================== *)

(* A mask that keeps its first entries and drops the others. *)
Fixpoint kept_then_dropped (mask : list bool) : bool :=
  match mask with
  | [] => true
  | true :: mask => kept_then_dropped mask
  | false :: mask => forallb negb mask
  end.

Section RetCheck.

Variable F : facts.
Variable sol : solution.
Variable preserve_direct_calls : bool.
Variable pres : should_preserve_direct_calls.
Variable unit_code_ids : list code_id.
Variable prepared : list code_id.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable codes : finite_map code_metadata.

(* What the first rebuild keeps of the parameters of the continuation [k]
   for [n] results ([apply_decisions] of
   FlambdaReaperCallingConventions.v), read off the masks. *)
Definition masks_decisions (masks : finite_map (list bool)) (k : continuation)
    (n : nat) : list bool :=
  firstn n
    (match lookup k masks with
     | Some mask => mask
     | None => []
     end
     ++ repeat true n).

(* A call: of code that keeps its calling convention, its continuations
   keep what it gives them; of code that changes it, the exception
   continuation keeps its first parameter, and the continuation keeps
   exactly the results that the code keeps (so the call returns to it
   with no wrapper), its first parameters. *)
Definition ret_call_ok (masks : finite_map (list bool)) (ap : apply_expr)
    : bool :=
  match
    apply_calling_convention_change F sol cannot_change code_deps
      unit_code_ids codes ap
  with
  | Not_changing_calling_convention => call_conts_kept masks ap
  | Changing_calling_convention _ return_decisions =>
    match lookup (ap_exn_continuation ap) masks with
    | Some (keep :: _) => keep
    | Some [] | None => true
    end
    && forallb (fun '(keep, decision) => Bool.eqb keep (is_kept decision))
         (combine
            (masks_decisions masks (ap_continuation ap)
               (length return_decisions))
            return_decisions)
    && match lookup (ap_continuation ap) masks with
       | Some mask => kept_then_dropped mask
       | None => true
       end
  end
  && call_kind_kept sol pres unit_code_ids prepared
       (rewrite_call_kind F sol preserve_direct_calls unit_code_ids ap)
       (ap_call_kind ap).

(* [plain_rebuild_expr] of FlambdaReaperUnboxingRefinesWithin4Spec.v with
   [ret_call_ok] at the calls. *)
Fixpoint ret_rebuild_expr (masks : finite_map (list bool)) (e : expr)
    : bool :=
  match e with
  | Let x _ defining_expr body =>
    match defining_expr with
    | Closure_of_set _ function_decls _ =>
      negb (s_has_usage sol (Node_variable x))
      || forallb (fun '(_, id) => apply_code_ok sol prepared id)
           function_decls
    | Prim (Unary (Box_number bn)) _ =>
      negb (s_has_usage sol (Node_variable x))
      || s_field_used sol (Node_variable x) (Field_boxed_number bn)
    | _ => true
    end
    && ret_rebuild_expr masks body
  | Let_static _ body => ret_rebuild_expr masks body
  | Let_cont_non_recursive k h body =>
    ret_rebuild_handler masks h
    && ret_rebuild_expr
         ((k, handler_mask sol (handler_is_exn_handler h) h) :: masks) body
  | Let_cont_recursive handlers body =>
    let masks :=
      map (fun '(k, h) => (k, handler_mask sol false h)) handlers ++ masks
    in
    forallb (fun '(_, h) => ret_rebuild_handler masks h) handlers
    && ret_rebuild_expr masks body
  | Apply ap => ret_call_ok masks ap
  | Apply_cont _ | Switch _ _ | Invalid => true
  end
with ret_rebuild_handler (masks : finite_map (list bool))
    (h : continuation_handler) : bool :=
  match h with
  | Handler _ _ handler => ret_rebuild_expr masks handler
  end.

End RetCheck.

(* The check of the bodies of the code of the unit, the return
   continuation of code that changes masked with the results it keeps,
   and of the term after the code. *)
Definition ret_rebuild (F : facts) (sol : solution)
    (preserve_direct_calls : bool) (pres : should_preserve_direct_calls)
    (cannot_change : node -> bool) (code_deps : finite_map code_dep)
    (e : expr) : bool :=
  let ids := static_names code_ids_bound e in
  let check :=
    ret_rebuild_expr F sol preserve_direct_calls pres ids
      (unit_code_ids_prepared e) cannot_change code_deps
      (bound_code_metadata e)
  in
  match e with
  | Let_static bindings body =>
    forallb
      (fun binding =>
         match binding with
         | Bind_code id (Code _ _ ret _ metadata code_body) =>
           check
             (match
                code_calling_convention_change sol cannot_change code_deps
                  ids id metadata
              with
              | Not_changing_calling_convention => []
              | Changing_calling_convention _ return_decisions =>
                [(ret, map is_kept return_decisions)]
              end)
             code_body
         | Bind_deleted_code _ | Bind_symbol _ _ => true
         end)
      bindings
    && check [] body
  | _ => check [] e
  end.

(* Each code of the unit, not tupled, with a return continuation other
   than its exception continuation, keeps its calling convention, or its
   decisions keep its first parameters and delete the others, and keep
   its first results and delete the others, one for each result. *)
Definition ret_code_ok (sol : solution) (cannot_change : node -> bool)
    (code_deps : finite_map code_dep) (unit_code_ids : list code_id)
    (e : expr) : bool :=
  forallb
    (fun binding =>
       match binding with
       | Bind_code id (Code params _ ret exn metadata _) =>
         negb (cm_is_tupled metadata) && negb (Pos.eqb ret exn)
         && match
              code_calling_convention_change sol cannot_change code_deps
                unit_code_ids id metadata
            with
            | Not_changing_calling_convention => true
            | Changing_calling_convention params_decisions return_decisions =>
              kept_then_deleted params_decisions
              && kept_then_deleted return_decisions
              && Nat.eqb (length return_decisions)
                   (length (unarize (cm_result_arity metadata)))
              && Nat.leb (length params) (length params_decisions)
            end
       | Bind_deleted_code _ | Bind_symbol _ _ => true
       end)
    (unit_code_bindings e).

(* A call of code that changes its calling convention gives one value to
   each parameter, as many arguments as the decisions of the parameters,
   which keep the first and delete the others; its decisions of the
   results are as many as its results; the arguments it keeps have a
   use. A call of code that keeps its calling convention keeps every
   argument ([args_kept]). *)
Definition ret_call_args_ok (F : facts) (sol : solution)
    (cannot_change : node -> bool) (code_deps : finite_map code_dep)
    (unit_code_ids : list code_id) (codes : finite_map code_metadata)
    (ap : apply_expr) : bool :=
  match
    apply_calling_convention_change F sol cannot_change code_deps
      unit_code_ids codes ap
  with
  | Not_changing_calling_convention => args_kept F sol ap
  | Changing_calling_convention params_decisions return_decisions =>
    Nat.eqb (length return_decisions)
      (length (unarize (ap_return_arity ap)))
    && forallb (fun kinds => Nat.eqb (length kinds) 1)
         (unarize_per_parameter (ap_args_arity ap))
    && Nat.eqb (length (ap_args ap))
         (length (unarize_per_parameter (ap_args_arity ap)))
    && Nat.eqb (length params_decisions) (length (ap_args ap))
    && kept_then_deleted params_decisions
    && forallb (simple_used sol)
         (firstn (length (kept_kinds params_decisions)) (ap_args ap))
  end.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* [cc_trailing_analysis_within_statement] of
   FlambdaReaperUnboxingRefinesWithin17CcSpec.v with code whose last
   results are deleted. *)
Definition ret_trailing_analysis_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    ret_code_ok (solution_of_tables T) (fun n => mem_node n cannot_change)
      (unit_code_deps flag u e) (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (ret_call_args_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    ret_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* [cc_trailing_ret_wk_refines_observably_statement] of
   FlambdaReaperUnboxingRefinesWithin17CcSpec.v with code whose last
   results are deleted. *)
Definition ret_trailing_ret_wk_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (slots : slot_kinds),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    ret_code_ok (solution_of_tables T) (fun n => mem_node n cannot_change)
      (unit_code_deps flag u e) (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (ret_call_args_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    ret_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e) e
    = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

(* Code 20 takes two parameters and returns two results; its second
   parameter has no use, and its caller, through the handler 21, uses
   only its first result. *)
Module RetResultExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30; 32] 31 6 7
    (make_code_metadata [Singleton Value; Singleton Value]
       [Singleton Value; Singleton Value])
    (return_to 6 [Var 30; Var 30]).

Definition call : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 20;
     ap_args := [Var 15; Var 16];
     ap_continuation := 21; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value; Singleton Value];
     ap_return_arity := [Singleton Value; Singleton Value] |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Let_cont_non_recursive 21
                (Handler [50; 51] (make_handler_metadata [Value; Value])
                   (return_to 1 [Var 50]))
                (Apply call))))).

Definition facts : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface unit_expr.

Definition tables : FlambdaReaperGraphSpec.tables :=
  match compute_least no_local facts 80 with
  | Some T => T
  | None => empty_tables
  end.

End RetResultExample.

(* With no code in [cannot_change], code 20 changes its calling
   convention, deleting its second parameter and its second result; the
   unit meets the checks and refines its rebuilt unit up to observation
   by [ret_trailing_ret_wk_refines_observably_statement]. *)
Definition ret_result_example_statement : Prop :=
  code_calling_convention_change
    (solution_of_tables RetResultExample.tables) (fun n => mem_node n [])
    (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
       RetResultExample.unit_expr)
    (static_names code_ids_bound RetResultExample.unit_expr) 20%positive
    (make_code_metadata [Singleton Value; Singleton Value]
       [Singleton Value; Singleton Value])
  = Changing_calling_convention [Keep Value; Delete] [Keep Value; Delete]
  ∧ ret_code_ok (solution_of_tables RetResultExample.tables)
      (fun n => mem_node n [])
      (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
         RetResultExample.unit_expr)
      (static_names code_ids_bound RetResultExample.unit_expr)
      RetResultExample.unit_expr
    = true
  ∧ ret_rebuild RetResultExample.facts
      (solution_of_tables RetResultExample.tables) true
      (should_preserve_of_flag Auto) (fun n => mem_node n [])
      (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
         RetResultExample.unit_expr)
      RetResultExample.unit_expr
    = true
  ∧ program_refines_observably RetResultExample.unit_expr
      (rebuild_unit_unbox_fixed RetResultExample.facts
         RetResultExample.tables []
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            RetResultExample.unit_expr)
         [] [] true RetResultExample.unit_expr).

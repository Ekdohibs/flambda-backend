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

(* The rebuild with unboxing refines its unit across the changes of
   representation of sets of closures, on a fragment wider than that of
   FlambdaReaperUnboxingRefinesClosuresParamsSpec.v: a direct call of code
   that unboxes its parameters, or of code that keeps its calling
   convention, may return through a wrapper of each rebuild. Calls of
   unknown arity of code that unboxes its parameters are not in the class
   of the statements that do not check the table of the calling
   conventions: the counterexample is below.

   This file is to be reviewed: the fragment ([repr_expr_g],
   [up_wraps_call], [keeps_wraps_call], [repr_up_unboxing_nr],
   [repr_flow_up_nr]), the statements, the class with calls of unknown
   arity ([up_unknown_call], [repr_flow_upx_nr]) and its counterexample.
   The proofs are in FlambdaReaperUnboxingRefinesClosuresUpProofs.v,
   FlambdaReaperUnboxingRefinesClosuresProofs.v and
   FlambdaReaperUnboxingRefinesClosuresSimProofs.v, which need no review.

   [repr_expr_g] is [repr_expr_p] of
   FlambdaReaperUnboxingRefinesClosuresParamsSpec.v with its calls those
   of a test [callp]: with [repr_call_p], it is that fragment. The fragment
   here ([repr_call_u]) adds two calls. [up_wraps_call]: a direct call of
   code of [up], as [up_call] has it (its arguments as [up_arg_ok] says),
   but to a continuation that need not take what the callee returns as it
   is, as FlambdaReaperUnboxingRefinesClosuresWrapsSpec.wraps_call has it
   ([wraps_cont_ok], [kinds_kept]): each rebuild then makes the call
   return to a wrapper of its own, which gives the continuation what it
   keeps; given the same results, the two wrappers give it the same
   values. [keeps_wraps_call]: a direct call of code that keeps its
   calling convention and returns, as
   FlambdaReaperUnboxingRefinesClosuresCallsSpec.repr_call_w has it, to a
   continuation of [wraps_cont_ok] with a decision for each result
   (FlambdaReaperRebuild.make_apply_wrapper makes the wrapper of the
   first rebuild, from the mask of the continuation); the sets of
   closures around it may change their representation. With types, the
   parameters of the wrapper of the first state what the continuation
   states of those it keeps, and those of the second what it states of
   those that its decisions neither delete nor unbox: the second holds
   where the first does.

   [repr_up_holds_params_statement]: the fragment holds that of
   FlambdaReaperUnboxingRefinesClosuresParamsSpec.v, for the same code
   [up].

   [rebuild_repr_up_refines_cc_statement],
   [rebuild_repr_up_observably_statement],
   [rebuild_repr_up_local_statement] and their [_with_types] forms: the
   statements of FlambdaReaperUnboxingRefinesClosuresParamsSpec.v with
   [repr_flow_up_nr] in place of [repr_flow_params_nr]; those are their
   instances, by the first statement.

   [repr_keeps_example_statement] ([KeepsWrapsExample]): code 54, which
   reads a block of its slot, kept in the table [cannot_change], is
   called with a continuation that drops the second of its two results;
   the block is unboxed and the set of the closure changes its
   representation. The unit is of [repr_flow_up_nr] (with no code in
   [up]) and not of [repr_flow_params_nr]; both rebuilds make the call
   return to a wrapper of their own, whose parameters have other names;
   the rebuilt unit refines the first rebuild, and the unit up to
   observation.

   Calls of unknown arity of code of [up] ([up_unknown_call]: the flow
   may bring code of [up] to the callee, the arguments as [up_arg_ok]
   says, any arity) widen the fragment ([repr_flow_upx_nr],
   [repr_upx_holds_up_statement]). Code whose witness of unknown arity is
   used cannot change its calling convention
   (FlambdaReaperCallingConventionsSpec.cc_code_id_unknown_arity), but
   [rebuild_repr_up_refines_cc_statement] and its [_with_types] form do
   not check the table. [repr_upx_example_statement]
   ([UnknownArityExample]) is a unit of the widened fragment that meets
   the other premises of [rebuild_repr_up_refines_cc_statement], with the
   table empty: the first rebuild changes the arity of the code to that
   of the call of unknown arity and exits, the rebuild in the mode of the
   fix goes wrong. So the statement on the widened fragment is false
   ([rebuild_repr_upx_refines_cc_false_statement]). The unit goes wrong
   at the call of unknown arity, whose arity is not that of the code, and
   the least table holds the code: the statements up to observation,
   which check the table, are not contradicted.

   What is left out, for the proof: calls of code of [up] of unknown
   arity, and calls of it whose code is not known, with the table checked
   (that the flow of the first rebuilt unit brings to a call of unknown
   arity only code of the table is not proved); code of [up] that never
   returns, or whose [my_closure] or results are unboxed; and the rest of
   what FlambdaReaperUnboxingRefinesClosuresOverSpec.v leaves out. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesClosuresCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesClosuresReachSpec
  FlambdaReaperUnboxingRefinesClosuresWrapsSpec
  FlambdaReaperUnboxingRefinesClosuresOverSpec
  FlambdaReaperUnboxingRefinesClosuresParamsSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaStaticsInScopeSpec.
Import ListNotations.

(* ======================================================================== *)
(* The fragment                                                             *)
(* ======================================================================== *)

Section Fragment.

Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable changed : list (node * closure_repr).
(* The [my_closure] of each code of the unit. *)
Variable my_closures : finite_map variable.
(* The code taken to never return. *)
Variable nr : code_id -> bool.
(* The code that the flow may bring to the callee of a call
   (FlambdaReaperUnboxingRefinesClosuresReachSpec.v). *)
Variable reach : bool -> variable -> code_id -> bool.
(* The code that what is left of an over-application may call. *)
Variable rem : code_id -> bool.
(* The code that may unbox its parameters. *)
Variable up : code_id -> bool.

Local Abbreviation plain_c := (plain_c unboxed changed).
Local Abbreviation changed_name := (changed_name changed).

(* A direct call of a plain variable [f] of code of [up], as [up_call] has
   it, but to a continuation of [wraps_cont_ok], which may take what the
   callee returns through a wrapper of each rebuild, the decisions of the
   results of the code keeping them at the kinds that the call returns
   them at ([kinds_kept]). *)
Definition up_wraps_call (C : finite_map (list decision * bool))
    (ap : apply_expr) : bool :=
  match ap_callee ap, code_id_actually_called F sol ap with
  | Var f, Some id =>
    up id && kind_calls (ap_call_kind ap) id
    && match lookup id codes, lookup id my_closures with
       | Some metadata, Some mc =>
         negb (code_never_returns sol code_deps id)
         && repr_option_eqb (changed_name (Node_variable f))
              (changed_name (Node_variable mc))
         && is_none (fields_of unboxed f)
         && arity_eqb (ap_args_arity ap) (cm_params_arity metadata)
         && arity_eqb (ap_return_arity ap) (cm_result_arity metadata)
         && Nat.eqb (length (ap_args ap))
              (length (unarize (cm_params_arity metadata)))
         && extra_args_ok unboxed changed C ap
         && match
              code_pdescs sol cannot_change code_deps unit_code_ids unboxed
                id metadata,
              code_change_u sol cannot_change code_deps unit_code_ids unboxed
                id metadata
            with
            | Some (pds, _), Changing_u pd rd =>
              forallb2 (up_arg_ok sol unboxed changed) pds (ap_args ap)
              && existsb (fun p => is_unbox (pd_decision p)) pds
              && Nat.eqb (length pd)
                   (length (unarize (cm_params_arity metadata)))
              && forallb decided rd
              && is_none
                   (my_closure_decision_u cannot_change code_deps
                      unit_code_ids unboxed id)
              && Nat.eqb (length rd)
                   (length (unarize (cm_result_arity metadata)))
              && kinds_kept rd (unarize (ap_return_arity ap))
              && wraps_cont_ok C (ap_continuation ap)
                   (unarize (ap_return_arity ap))
            | _, _ => false
            end
       | _, _ => false
       end
  | _, _ => false
  end.

(* A direct call of a plain variable [f] of code not of [up] that keeps
   its calling convention and returns, as [repr_call_w] has it (the
   callee changed as the [my_closure] of the code, the arities of the
   code, plain arguments at the same mask in both rebuilds, the extra
   arguments of the exception continuation plain), but to a continuation
   of [wraps_cont_ok] with, if it may be applied, a decision for each
   result: each rebuild then makes the call return to a wrapper of its own
   if the continuation does not keep every result. *)
Definition keeps_wraps_call (C : finite_map (list decision * bool))
    (ap : apply_expr) : bool :=
  match ap_callee ap, code_id_actually_called F sol ap with
  | Var f, Some id =>
    negb (up id) && kind_calls (ap_call_kind ap) id
    && match lookup id codes, lookup id my_closures with
       | Some metadata, Some mc =>
         negb (code_never_returns sol code_deps id)
         && repr_option_eqb (changed_name (Node_variable f))
              (changed_name (Node_variable mc))
         && is_none (fields_of unboxed f)
         && arity_eqb (ap_args_arity ap) (cm_params_arity metadata)
         && arity_eqb (ap_return_arity ap) (cm_result_arity metadata)
         && forallb plain_c (ap_args ap)
         && extra_args_ok unboxed changed C ap
         && match
              code_change_u sol cannot_change code_deps unit_code_ids unboxed
                id metadata
            with
            | Not_changing_u =>
              kept_args_ok F sol code_deps codes unboxed f ap
              && wraps_cont_ok C (ap_continuation ap)
                   (unarize (ap_return_arity ap))
              && match lookup (ap_continuation ap) C with
                 | Some (ds, _) =>
                   Nat.eqb (length ds) (length (unarize (ap_return_arity ap)))
                 | None => true
                 end
            | Changing_u _ _ => false
            end
       | _, _ => false
       end
  | _, _ => false
  end.

(* A call of [repr_call_p], or one of [up_wraps_call] or of
   [keeps_wraps_call]. *)
Definition repr_call_u (C : finite_map (list decision * bool))
    (ap : apply_expr) : bool :=
  repr_call_p F sol cannot_change code_deps unit_code_ids codes unboxed
    changed my_closures nr reach rem up C ap
  || up_wraps_call C ap || keeps_wraps_call C ap.

(* The calls of the fragment. *)
Variable callp : finite_map (list decision * bool) -> apply_expr -> bool.

(* [repr_expr_p], [repr_handler_p], [repr_binding_p] and [repr_code_p] of
   FlambdaReaperUnboxingRefinesClosuresParamsSpec.v, with the calls of
   [callp]. *)
Fixpoint repr_expr_g (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (e : expr) {struct e} : bool :=
  match e with
  | Let x kind d body =>
    kind_ok kind
    && match fields_of unboxed x, changed_name (Node_variable x) with
       | Some fields, None =>
         (unboxed_binding_ok unboxed sol kinds x kind d fields
          && no_changed changed d)
         || unboxed_slot_read_ok unboxed changed x kind d fields
       | None, None =>
         (plain_binding_ok unboxed x kind d && no_changed changed d)
         || plain_set_ok unboxed changed x d body
         || plain_slot_read_ok unboxed changed d
       | None, Some r => changed_set_ok F sol unboxed changed x kind d body r
       | Some _, Some _ => false
       end
    && repr_expr_g ((x, kind) :: kinds) C body
  | Let_static bindings body =>
    forallb repr_binding_g bindings && repr_expr_g kinds C body
  | Let_cont_non_recursive k h body =>
    let ds := handler_decisions true sol unboxed (handler_is_exn_handler h) h in
    repr_handler_g kinds C ds h
    && repr_expr_g kinds ((k, (normed ds, true)) :: C) body
  | Let_cont_recursive handlers body =>
    let C' :=
      map
        (fun '(k, h) =>
           (k, (normed (handler_decisions true sol unboxed false h), true)))
        handlers
      ++ C
    in
    forallb
      (fun '(_, h) =>
         repr_handler_g kinds C' (handler_decisions true sol unboxed false h)
           h)
      handlers
    && repr_expr_g kinds C' body
  | Apply ap => callp C ap
  | Apply_cont ac => apply_cont_ok_w unboxed changed C ac
  | Switch scrutinee arms =>
    plain_c scrutinee
    && forallb (fun '(_, ac) => apply_cont_ok_w unboxed changed C ac) arms
  | Invalid => true
  end
with repr_handler_g (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (ds : list decision)
    (h : continuation_handler) {struct h} : bool :=
  match h with
  | Handler params metadata handler =>
    Nat.eqb (length params) (length (hm_params_kinds metadata))
    && forallb kind_ok (hm_params_kinds metadata)
    && forallb decided (normed ds)
    && forallb (fun x => plain_c (Var x)) params
    && repr_expr_g (rev (combine params (hm_params_kinds metadata)) ++ kinds)
         C handler
  end
with repr_binding_g (binding : static_binding) {struct binding} : bool :=
  match binding with
  | Bind_code id c => repr_code_g id c
  | Bind_deleted_code _ => true
  | Bind_symbol _ (Static_const_block _ fields) => forallb plain_c fields
  | Bind_symbol _ _ => false
  end
with repr_code_g (id : code_id) (c : code) {struct c} : bool :=
  match c with
  | Code params my_closure ret exn metadata body =>
    match lookup id codes with
    | Some metadata' => code_metadata_eqb metadata metadata'
    | None => false
    end
    && match lookup id my_closures with
       | Some mc => Pos.eqb mc my_closure
       | None => false
       end
    && code_params_p sol cannot_change code_deps unit_code_ids unboxed
         changed up id metadata params
    && is_none (fields_of unboxed my_closure)
    && negb (Pos.eqb ret exn)
    && match
         code_change_u sol cannot_change code_deps unit_code_ids unboxed id
           metadata
       with
       | Changing_u pd rd =>
         (up id || forallb decided pd) && forallb decided rd
         && Nat.eqb (length params) (length pd)
         && Nat.eqb (length pd) (length (unarize (cm_params_arity metadata)))
         && Nat.eqb (length rd) (length (unarize (cm_result_arity metadata)))
         && is_none
              (my_closure_decision_u cannot_change code_deps unit_code_ids
                 unboxed id)
         && repr_expr_g
              (rev ((my_closure, Value)
                    :: with_kinds params (unarize (cm_params_arity metadata))))
              [(ret, (rd, true));
               (exn, (code_exn_ds sol code_deps unboxed id, false))]
              body
       | Not_changing_u =>
         negb (cm_is_tupled metadata)
         && match lookup id code_deps with
            | Some cd =>
              let rds :=
                normed
                  (fixed_arity_decisions sol unboxed (cd_return cd)
                     (unarize (cm_result_arity metadata)))
              in
              forallb decided rds
              && repr_expr_g
                   (rev ((my_closure, Value)
                         :: with_kinds params
                              (unarize (cm_params_arity metadata))))
                   [(ret, (rds, true));
                    (exn, (code_exn_ds sol code_deps unboxed id, false))]
                   body
            | None => false
            end
       end
    && (negb (nr id)
        || negb (among ret (live_conts F sol code_deps codes body)))
  end.


End Fragment.

(* The unit [e] is of the fragment, for the unboxing and the changes of
   representation that the tables give from its graph [F], the code [nr]
   taken to never return, the code [reach] that the flow may bring to the
   callee of a call, the code [rem] that what is left of an
   over-application may call, and the code [up] that may unbox its
   parameters. *)
Definition repr_up_unboxing_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (reach : bool -> variable -> code_id -> bool) (rem : code_id -> bool)
    (e : expr) : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  let changed :=
    unit_changed_representations is_local F T dominated to_unbox tcr e
  in
  repr_expr_g F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    changed (bound_code_my_closures e) nr up
    (repr_call_u F (solution_of_tables T) (fun n => mem_node n cannot_change)
       code_deps (static_names code_ids_bound e) (bound_code_metadata e)
       unboxed changed (bound_code_my_closures e) nr reach rem up)
    [] [] e
  && check_unboxed_uses F T unboxed.

(* The flow and the code of what is left of an over-application being read
   off the facts [F1] and the tables [T1] of the first rebuilt unit. *)
Definition repr_flow_up_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  repr_up_unboxing_nr nr up is_local F T cannot_change code_deps
    dominated to_unbox tcr (flow_reach2 F1 T1) (rem_reach F1 T1) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The fragment holds that of
   FlambdaReaperUnboxingRefinesClosuresParamsSpec.v. *)
Definition repr_up_holds_params_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    repr_params_unboxing_nr nr up is_local F T cannot_change code_deps
      dominated to_unbox tcr reach rem e
    = true ->
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr reach rem e
    = true.

Definition rebuild_repr_up_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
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
    repr_flow_up_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

Definition rebuild_repr_up_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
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
    repr_flow_up_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

(* The same with local fields: the tables pass the check of the fix
   too (FlambdaReaperLocalFieldsSpec.v). *)
Definition rebuild_repr_up_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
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
    repr_flow_up_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
         cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
         preserve_direct_calls e).

(* ======================================================================== *)
(* With types                                                               *)
(* ======================================================================== *)

(* The rebuild with unboxing and changes of representation of the reaper
   with types in the mode of the fix refines the rebuild with types and
   changes of calling convention, with no set of closures given to the
   rewriting, on the wider fragment, with the premises of
   [rebuild_repr_wraps_with_types_refines_cc_statement]
   (FlambdaReaperUnboxingRefinesClosuresWrapsSpec.v). *)
Definition rebuild_repr_up_with_types_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_up_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

(* The unit rebuilt with unboxing and changes of representation by the
   reaper with types refines the unit up to observation, with the
   premises of [rebuild_repr_wraps_with_types_local_statement] but the
   fragment. *)
Definition rebuild_repr_up_with_types_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_up_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

(* The same without local fields. *)
Definition rebuild_repr_up_with_types_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool),
    FlambdaReaperLeastSpec.least_solution is_local (traverse_unit flag u e) T ->
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    distinct (FlambdaStaticsInScopeSpec.bound_continuations e) = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
         cannot_change preserve_direct_calls)
    = true ->
    check_closed is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    check_local_reads_used is_local
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1
    = true ->
    repr_flow_up_nr nr up is_local (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
      (traverse_unit flag u
         (FlambdaReaperTypesSpec.first_rebuild_with_types flag is_local u e T
            cannot_change preserve_direct_calls))
      T1 e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (FlambdaReaperTypes.rebuild_unit_unbox_repr_fixed_with_types is_local
         (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
         dominated to_unbox tcr preserve_direct_calls e).

(* ======================================================================== *)
(* Calls of unknown arity of code of [up]                                   *)
(* ======================================================================== *)

Section Unknown.

Variable F : facts.
Variable sol : solution.
Variable cannot_change : node -> bool.
Variable code_deps : finite_map code_dep.
Variable unit_code_ids : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable changed : list (node * closure_repr).
Variable my_closures : finite_map variable.
Variable nr : code_id -> bool.
Variable reach : bool -> variable -> code_id -> bool.
Variable rem : code_id -> bool.
Variable up : code_id -> bool.

Local Abbreviation changed_name := (changed_name changed).

(* A call of unknown arity of a variable [f] not unboxed, the extra
   arguments of its exception continuation plain, of which the flow may
   bring to [f] ([reach false f]) code of [up] that returns, as [up_call]
   has a direct call of it: [f] changed as the [my_closure] of the code,
   the arguments as [up_arg_ok] says for the decisions of its parameters,
   its results decided and taken as they are by the continuation. As a
   call of unknown arity, it has any arity. *)
Definition up_unknown_call (C : finite_map (list decision * bool))
    (ap : apply_expr) : bool :=
  match ap_callee ap, ap_call_kind ap with
  | Var f, Indirect_unknown_arity =>
    is_none (fields_of unboxed f)
    && extra_args_ok unboxed changed C ap
    && existsb
         (fun '(id, metadata) =>
            up id && reach false f id
            && negb (code_never_returns sol code_deps id)
            && match lookup id my_closures with
               | Some mc =>
                 repr_option_eqb (changed_name (Node_variable f))
                   (changed_name (Node_variable mc))
               | None => false
               end
            && match
                 code_pdescs sol cannot_change code_deps unit_code_ids
                   unboxed id metadata,
                 code_change_u sol cannot_change code_deps unit_code_ids
                   unboxed id metadata
               with
               | Some (pds, _), Changing_u _ rd =>
                 forallb2 (up_arg_ok sol unboxed changed) pds (ap_args ap)
                 && forallb decided rd
                 && returns_ok C (ap_continuation ap) rd
               | _, _ => false
               end)
         codes
  | _, _ => false
  end.

(* A call of [repr_call_u], or one of [up_unknown_call]. *)
Definition repr_call_ux (C : finite_map (list decision * bool))
    (ap : apply_expr) : bool :=
  repr_call_u F sol cannot_change code_deps unit_code_ids codes unboxed
    changed my_closures nr reach rem up C ap
  || up_unknown_call C ap.

End Unknown.

(* The fragment of [repr_up_unboxing_nr] with the calls of
   [repr_call_ux]. *)
Definition repr_upx_unboxing_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (reach : bool -> variable -> code_id -> bool) (rem : code_id -> bool)
    (e : expr) : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  let changed :=
    unit_changed_representations is_local F T dominated to_unbox tcr e
  in
  repr_expr_g F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    changed (bound_code_my_closures e) nr up
    (repr_call_ux F (solution_of_tables T) (fun n => mem_node n cannot_change)
       code_deps (static_names code_ids_bound e) (bound_code_metadata e)
       unboxed changed (bound_code_my_closures e) nr reach rem up)
    [] [] e
  && check_unboxed_uses F T unboxed.

(* The same, the flow read off the first rebuilt unit. *)
Definition repr_flow_upx_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  repr_upx_unboxing_nr nr up is_local F T cannot_change code_deps
    dominated to_unbox tcr (flow_reach2 F1 T1) (rem_reach F1 T1) e.

(* The fragment holds that of [repr_up_unboxing_nr]. *)
Definition repr_upx_holds_up_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr reach rem e
    = true ->
    repr_upx_unboxing_nr nr up is_local F T cannot_change code_deps
      dominated to_unbox tcr reach rem e
    = true.

(* The example: code 54 reads the field 0 of its parameter [x40]; the
   unit calls the closure [x60] of 54 directly with the block [x11] of 32
   and 5, its continuation 20 dropping the result, then at unknown arity
   with [x11], at the arity [Unboxed_product [Singleton Value]], which is
   not that of 54, to the exit. With the least tables and the table
   [cannot_change] empty, which is not closed (the least closed table
   holds 54, whose witness of unknown arity is used), the rules unbox
   [x11] and [x40], and 54 changes its calling convention. *)
Module UnknownArityExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code_54 : code :=
  Code [40] 41 3 4 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 50 Value (load 0 (Var 40)) (return_to 3 [Var 50])).

Definition arity1 : arity := [Unboxed_product [Singleton Value]].

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54]
    (Let 11 Value (make_block [int 32; int 5])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [])
          (Let_cont_non_recursive 20
             (Handler [21] (make_handler_metadata [Value])
                (Apply
                   {| ap_callee := Var 60;
                      ap_call_kind := Indirect_unknown_arity;
                      ap_args := [Var 11]; ap_continuation := 1;
                      ap_exn_continuation := 2; ap_exn_extra_args := [];
                      ap_args_arity := arity1; ap_return_arity := arity1 |}))
             (Apply
                {| ap_callee := Var 60; ap_call_kind := Direct 54;
                   ap_args := [Var 11]; ap_continuation := 20;
                   ap_exn_continuation := 2; ap_exn_extra_args := [];
                   ap_args_arity := [Singleton Value];
                   ap_return_arity := [Singleton Value] |})))).

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

Definition dominated : list (node * node) := derive_dominated tables.

Definition to_unbox : list node :=
  derive_to_unbox no_local facts tables [] max_unbox_size false.

Definition tcr : list node :=
  derive_to_change_representation no_local facts tables [] max_unbox_size
    false to_unbox.

Definition code_deps : finite_map code_dep :=
  unit_code_deps Auto interface unit_expr.

(* The first rebuilt unit, analysed again. *)
Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables [] true).

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

End UnknownArityExample.

(* The example meets the premises of [rebuild_repr_up_refines_cc_statement]
   but for the fragment, and is of [repr_flow_upx_nr] with 54 in [up]: the
   flow brings 54 to the callee of the call of unknown arity. The first
   rebuild changes the arity of 54 to that of the call of unknown arity,
   which enters it with the block and exits with 32; the rebuild in the
   mode of the fix gives the code the variable of the field 0 of [x40] in
   place of [x40] and leaves the argument [x11] of the call of unknown
   arity, which it no longer binds, as it is: its run goes wrong. The unit
   goes wrong too, at the call of unknown arity, whose arity is not that
   of 54. *)
Definition repr_upx_example_statement : Prop :=
  let F := UnknownArityExample.facts in
  let T := UnknownArityExample.tables in
  let e := UnknownArityExample.unit_expr in
  let first := first_rebuild Auto Examples.interface e T [] true in
  let rebuilt :=
    rebuild_unit_unbox_repr_fixed Examples.no_local F T []
      UnknownArityExample.code_deps UnknownArityExample.dominated
      UnknownArityExample.to_unbox UnknownArityExample.tcr true e
  in
  in_flow_fragment e = true
  ∧ check_closed Examples.no_local F T = true
  ∧ in_heap_fragment first = true
  ∧ check_closed Examples.no_local UnknownArityExample.facts1
      UnknownArityExample.tables1
    = true
  ∧ check_local_reads_used Examples.no_local UnknownArityExample.facts1
      UnknownArityExample.tables1
    = true
  ∧ check_unboxed_reads F T UnknownArityExample.dominated
      UnknownArityExample.to_unbox
    = true
  ∧ repr_flow_upx_nr (fun _ => false) (fun id => Pos.eqb id 54)
      Examples.no_local F T [] UnknownArityExample.code_deps
      UnknownArityExample.dominated UnknownArityExample.to_unbox
      UnknownArityExample.tcr UnknownArityExample.facts1
      UnknownArityExample.tables1 e
    = true
  ∧ repr_flow_up_nr (fun _ => false) (fun id => Pos.eqb id 54)
      Examples.no_local F T [] UnknownArityExample.code_deps
      UnknownArityExample.dominated UnknownArityExample.to_unbox
      UnknownArityExample.tcr UnknownArityExample.facts1
      UnknownArityExample.tables1 e
    = false
  ∧ flow_reach2 UnknownArityExample.facts1 UnknownArityExample.tables1
      false 60%positive 54%positive
    = true
  ∧ check_cc_closed F T [] = false
  ∧ derive_cannot_change F T = [Node_code_id 54%positive]
  ∧ behaves (State e [] [] empty_static_env empty_heap no_reads) Goes_wrong
  ∧ behaves (State first [] [] empty_static_env empty_heap no_reads)
      (Exits 1%positive [Value_const (Tagged_immediate 32%Z)] empty_heap)
  ∧ behaves (State rebuilt [] [] empty_static_env empty_heap no_reads)
      Goes_wrong
  ∧ ~ program_refines first rebuilt.

(* So [rebuild_repr_up_refines_cc_statement] with [repr_flow_upx_nr] in
   place of [repr_flow_up_nr] is false: the calls of unknown arity of code
   of [up] are not in the class of the statements without
   [check_cc_closed]. *)
Definition rebuild_repr_upx_refines_cc_false_statement : Prop :=
  ~ (∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
       (u : unit_interface) (e : expr) (T T1 : tables)
       (cannot_change : list node) (dominated : list (node * node))
       (to_unbox tcr : list node) (preserve_direct_calls : bool)
       (nr up : code_id -> bool),
       is_local_slots_only is_local ->
       in_flow_fragment e = true ->
       check_closed is_local (traverse_unit flag u e) T = true ->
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
       check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox
       = true ->
       program_refines
         (first_rebuild flag u e T cannot_change preserve_direct_calls)
         (rebuild_unit_unbox_repr_fixed is_local (traverse_unit flag u e) T
            cannot_change (unit_code_deps flag u e) dominated to_unbox tcr
            preserve_direct_calls e)).

(* ======================================================================== *)
(* A call of code that keeps its calling convention through wrappers        *)
(* ======================================================================== *)

(* The example of [keeps_wraps_call]: code 54 reads its slot 80, which
   holds the block [x10] of 7 and 8, and returns two results, the sum of
   the fields of the block and of its parameter, and the field 0; the
   unit calls the closure [x60] of 54 with 32, to the continuation 20,
   which exits with the first result and drops the second. The table
   [cannot_change] holds 54, which keeps its calling convention (the
   least table is empty). With the least tables, the rules unbox [x10],
   and the set of [x60] changes its representation. *)
Module KeepsWrapsExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition add (a b : simple) : named :=
  Prim (Binary (Int_arith Standard_tagged_immediate Add)) [a; b].

Definition code_54 : code :=
  Code [40] 41 3 4
    (make_code_metadata [Singleton Value] [Singleton Value; Singleton Value])
    (Let 45 Value (Project_value_slot_from 70 80 (Var 41))
       (Let 46 Value (load 0 (Var 45))
          (Let 47 Value (load 1 (Var 45))
             (Let 48 Value (add (Var 46) (Var 47))
                (Let 49 Value (add (Var 48) (Var 40))
                   (return_to 3 [Var 49; Var 46])))))).

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
          (Let_cont_non_recursive 20
             (Handler [21; 22] (make_handler_metadata [Value; Value])
                (return_to 1 [Var 21]))
             (Apply
                {| ap_callee := Var 60; ap_call_kind := Direct 54;
                   ap_args := [int 32]; ap_continuation := 20;
                   ap_exn_continuation := 2; ap_exn_extra_args := [];
                   ap_args_arity := [Singleton Value];
                   ap_return_arity := [Singleton Value; Singleton Value]
                |})))).

Definition cannot_change : list node := [Node_code_id 54].

Definition facts : facts := traverse_unit Auto interface unit_expr.

Definition tables : tables :=
  match FlambdaReaperLeast.compute_least no_local facts 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

Definition dominated : list (node * node) := derive_dominated tables.

Definition to_unbox : list node :=
  derive_to_unbox no_local facts tables cannot_change max_unbox_size false.

Definition tcr : list node :=
  derive_to_change_representation no_local facts tables cannot_change
    max_unbox_size false to_unbox.

Definition code_deps : finite_map code_dep :=
  unit_code_deps Auto interface unit_expr.

(* The first rebuilt unit, analysed again. *)
Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface
    (first_rebuild Auto interface unit_expr tables cannot_change true).

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* The unit rebuilt with the change of calling conventions alone: the
   call returns to the wrapper 61 of parameters 61 and 62, which gives
   the continuation 20 the first. *)
Definition first_rebuilt : expr :=
  Let_static [Bind_code 54 code_54]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
          (Let_cont_non_recursive 20
             (Handler [21] (make_handler_metadata [Value])
                (return_to 1 [Var 21]))
             (Let_cont_non_recursive 61
                (Handler [61; 62] (make_handler_metadata [Value; Value])
                   (return_to 20 [Var 61]))
                (Apply
                   {| ap_callee := Var 60; ap_call_kind := Direct 54;
                      ap_args := [int 32]; ap_continuation := 61;
                      ap_exn_continuation := 2; ap_exn_extra_args := [];
                      ap_args_arity := [Singleton Value];
                      ap_return_arity := [Singleton Value; Singleton Value]
                   |}))))).

(* The rebuild in the mode of the fix: [x10] is the variables 63 and 64,
   the new slots 81 and 82 of the set, which the code reads into the
   variables 61 and 62 of the fields of [x45]; the call returns to the
   wrapper 65 of parameters 65 and 66, which gives the continuation 20
   the first. *)
Definition rebuilt : expr :=
  Let_static
    [Bind_code 54
       (Code [40] 41 3 4
          (make_code_metadata [Singleton Value]
             [Singleton Value; Singleton Value])
          (Let 62 Value (Project_value_slot_from 83 82 (Var 41))
             (Let 61 Value (Project_value_slot_from 83 81 (Var 41))
                (Let 46 Value (Simple (Var 61))
                   (Let 47 Value (Simple (Var 62))
                      (Let 48 Value (add (Var 46) (Var 47))
                         (Let 49 Value (add (Var 48) (Var 40))
                            (return_to 3 [Var 49; Var 46]))))))))]
    (Let 64 Value (Simple (int 8))
       (Let 63 Value (Simple (int 7))
          (Let 60 Value
             (Closure_of_set 83 [(83, 54)] [(81, Var 63); (82, Var 64)])
             (Let_cont_non_recursive 20
                (Handler [21] (make_handler_metadata [Value])
                   (return_to 1 [Var 21]))
                (Let_cont_non_recursive 65
                   (Handler [65; 66] (make_handler_metadata [Value; Value])
                      (return_to 20 [Var 65]))
                   (Apply
                      {| ap_callee := Var 60; ap_call_kind := Direct 54;
                         ap_args := [int 32]; ap_continuation := 65;
                         ap_exn_continuation := 2; ap_exn_extra_args := [];
                         ap_args_arity := [Singleton Value];
                         ap_return_arity :=
                           [Singleton Value; Singleton Value] |})))))).

End KeepsWrapsExample.

(* The unit is not of [repr_flow_params_nr] and is of [repr_flow_up_nr],
   with no code in [up] and none taken to never return: both rebuilds
   make the call return to a wrapper of their own ([first_rebuilt],
   [rebuilt]), the parameters of the wrapper of the second rebuild being
   other names (61 is there a variable of a field of [x45]); the unit and
   the rebuilt unit exit with 47; the rebuilt unit refines the first
   rebuild, and the unit up to observation. *)
Definition repr_keeps_example_statement : Prop :=
  repr_flow_params_nr (fun _ => false) (fun _ => false) Examples.no_local
    KeepsWrapsExample.facts KeepsWrapsExample.tables
    KeepsWrapsExample.cannot_change KeepsWrapsExample.code_deps
    KeepsWrapsExample.dominated KeepsWrapsExample.to_unbox
    KeepsWrapsExample.tcr KeepsWrapsExample.facts1 KeepsWrapsExample.tables1
    KeepsWrapsExample.unit_expr
  = false
  ∧ repr_flow_up_nr (fun _ => false) (fun _ => false) Examples.no_local
      KeepsWrapsExample.facts KeepsWrapsExample.tables
      KeepsWrapsExample.cannot_change KeepsWrapsExample.code_deps
      KeepsWrapsExample.dominated KeepsWrapsExample.to_unbox
      KeepsWrapsExample.tcr KeepsWrapsExample.facts1
      KeepsWrapsExample.tables1 KeepsWrapsExample.unit_expr
    = true
  ∧ KeepsWrapsExample.to_unbox = [Node_variable 10%positive]
  ∧ mem_node (Node_variable 60%positive) KeepsWrapsExample.tcr = true
  ∧ check_cc_closed KeepsWrapsExample.facts KeepsWrapsExample.tables
      KeepsWrapsExample.cannot_change
    = true
  ∧ first_rebuild Auto Examples.interface KeepsWrapsExample.unit_expr
      KeepsWrapsExample.tables KeepsWrapsExample.cannot_change true
    = KeepsWrapsExample.first_rebuilt
  ∧ rebuild_unit_unbox_repr_fixed Examples.no_local KeepsWrapsExample.facts
      KeepsWrapsExample.tables KeepsWrapsExample.cannot_change
      KeepsWrapsExample.code_deps KeepsWrapsExample.dominated
      KeepsWrapsExample.to_unbox KeepsWrapsExample.tcr true
      KeepsWrapsExample.unit_expr
    = KeepsWrapsExample.rebuilt
  ∧ run 40
      (State KeepsWrapsExample.unit_expr [] [] empty_static_env empty_heap
         no_reads)
    = Exit 1%positive [Value_const (Tagged_immediate 47%Z)] [] []
  ∧ run 40
      (State KeepsWrapsExample.rebuilt [] [] empty_static_env empty_heap
         no_reads)
    = Exit 1%positive [Value_const (Tagged_immediate 47%Z)] [] []
  ∧ program_refines KeepsWrapsExample.first_rebuilt KeepsWrapsExample.rebuilt
  ∧ program_refines_observably KeepsWrapsExample.unit_expr
      KeepsWrapsExample.rebuilt.

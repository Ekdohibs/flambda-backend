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
   FlambdaReaperUnboxingRefinesClosuresOverSpec.v: code may unbox its
   parameters, and a direct call then gives it the variables of the
   fields of its arguments.

   This file is to be reviewed: the fragment ([repr_params_unboxing_nr],
   [repr_flow_params_nr]), the statements and the example. The proofs are
   in FlambdaReaperUnboxingRefinesClosuresParamsProofs.v,
   FlambdaReaperUnboxingRefinesClosuresProofs.v and
   FlambdaReaperUnboxingRefinesClosuresSimProofs.v, which need no review.

   The fragment is that of FlambdaReaperUnboxingRefinesClosuresOverSpec.v
   with a set of code [up], the code that may unbox its parameters. Code
   of [up] changes its calling convention, and its parameters are as the
   decisions of that change say ([code_params_p]): those of
   FlambdaReaperUnboxingRefinesCallsSpec.v ([pdesc_ok], [code_param_ok]:
   a parameter that the change unboxes is unboxed at the same paths), not
   changed, one at least unboxed, and each that the change unboxes kept
   by the first rebuild ([up_param_ok]). A direct call of code of [up]
   ([up_call]) is a call of [repr_call_w] of code that changes its calling
   convention, but of code that returns, whose arguments for the
   parameters that the code unboxes are variables with a use, unboxed
   with fields alike, not changed, and plain for those that it keeps
   ([up_arg_ok]). Every other call enters no code of [up] ([avoids_up]):
   neither the code that it is known to call nor the code that the flow
   may bring to its callee or to what is left of an over-application.

   [repr_params_holds_over_statement]: the fragment holds that of
   FlambdaReaperUnboxingRefinesClosuresOverSpec.v, with no code of [up].

   [rebuild_repr_params_refines_cc_statement],
   [rebuild_repr_params_observably_statement],
   [rebuild_repr_params_local_statement] and their [_with_types] forms:
   the statements of FlambdaReaperUnboxingRefinesClosuresOverSpec.v with
   [repr_flow_params_nr], for any [up], in place of [repr_flow_over_nr];
   those are their instances, by the first statement.

   What is left out, for the proof: code of [up] that never returns, or
   whose [my_closure] or results are unboxed; calls of code of [up]
   through wrappers or of unknown arity; and the rest of what
   FlambdaReaperUnboxingRefinesClosuresOverSpec.v leaves out.

   [repr_params_example_statement] ([ParamsExample]): the unit of
   FlambdaReaperUnboxingRefinesClosuresSpec.TwoFieldsExample, whose code
   54 also reads the field 0 of its parameter [x40], called with the
   block [x11] of 32 and 5. With the least tables, the rules unbox [x10]
   (stored in the slot of the set of [x60], which changes its
   representation) and [x11], which dominates the parameter [x40]: the
   code 54 changes its calling convention, its parameter unboxed into
   the variable 63 of its field 0. The unit is not of
   [repr_over_unboxing_nr] (for any code taken to never return, any flow
   and any code of what is left of an over-application), and is of
   [repr_flow_params_nr] with the code 54 in [up]. The unit rebuilt with
   the change of calling conventions alone ([first_rebuild]) is
   [first_rebuilt]; the rebuild in the mode of the fix is [rebuilt],
   which binds the variable 67 of the field 0 of [x11] to 32 and gives it
   to the call; the unit and the rebuilt unit exit with 47; the rebuilt
   unit refines the first rebuild, and the unit up to observation. *)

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
  FlambdaReaperUnboxingRefinesClosuresOverSpec.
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

(* A parameter [x] of code of [up], of the decision [p]: unboxed, not
   changed, and kept by the first rebuild, if the decision unboxes it;
   plain if the decision keeps or deletes it. *)
Definition up_param_ok (x : variable) (p : pdesc) : bool :=
  match pd_decision p with
  | Unbox _ =>
    negb (is_none (fields_of unboxed x))
    && is_none (changed_name (Node_variable x)) && pd_keep p
  | Decided _ => plain_c (Var x)
  | Keep_unused _ => false
  end.

(* The parameters [params] of the code [id]: plain; for code of [up], of
   the decisions of the change of its calling convention
   (FlambdaReaperUnboxingRefinesCallsSpec.code_pdescs), as
   FlambdaReaperUnboxingRefinesCallsSpec.v and [up_param_ok] ask, one of
   them at least unboxed. *)
Definition code_params_p (id : code_id) (metadata : code_metadata)
    (params : list variable) : bool :=
  if up id
  then
    match
      code_pdescs sol cannot_change code_deps unit_code_ids unboxed id
        metadata
    with
    | Some (pds, _) =>
      forallb pdesc_ok pds && forallb2 (code_param_ok unboxed) params pds
      && forallb2 up_param_ok params pds
      && existsb (fun p => is_unbox (pd_decision p)) pds
    | None => false
    end
  else forallb (fun x => plain_c (Var x)) params.

(* A call enters no code of [up]: the code that it is known to call is
   not of [up], nor the code that the flow may bring to its callee, or to
   what is left of an over-application. *)
Definition avoids_up (ap : apply_expr) : bool :=
  match code_id_actually_called F sol ap with
  | Some id => negb (up id)
  | None => true
  end
  && match ap_callee ap with
     | Var f =>
       forallb
         (fun '(id, _) =>
            negb (up id && (reach true f id || reach false f id || rem id)))
         codes
     | _ => true
     end.

(* The argument [a] given to a parameter of code of [up] of the decision
   [p]: to a parameter that the code unboxes, which the first rebuild
   keeps, a variable with a use, unboxed with fields alike, not changed;
   to one that it keeps, a plain name. *)
Definition up_arg_ok (p : pdesc) (a : simple) : bool :=
  match pd_decision p with
  | Unbox fields =>
    match a with
    | Var y =>
      match fields_of unboxed y with
      | Some fields_y =>
        negb
          (is_none
             (unboxed_field_pairs Value (Unboxed fields) (Unboxed fields_y)))
        && is_none (changed_name (Node_variable y))
        && s_has_usage sol (Node_variable y) && pd_keep p
      | None => false
      end
    | Symbol _ | Const _ => false
    end
  | Decided (Keep _) => plain_c a
  | Decided Delete => true
  | Keep_unused _ => false
  end.

(* A direct call of a plain variable [f] of code of [up] that changes its
   calling convention, as [repr_call_w] has a direct call of code that
   changes it (the callee changed as the [my_closure] of the code, the
   arities of the code, the extra arguments of the exception continuation
   plain, the results decided, [my_closure] not unboxed, a continuation
   that takes the results as they are), but of code that may return, with
   its arguments, one for each parameter, as [up_arg_ok] says. *)
Definition up_call (C : finite_map (list decision * bool))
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
              forallb2 up_arg_ok pds (ap_args ap)
              && existsb (fun p => is_unbox (pd_decision p)) pds
              && Nat.eqb (length pd)
                   (length (unarize (cm_params_arity metadata)))
              && forallb decided rd
              && is_none
                   (my_closure_decision_u cannot_change code_deps
                      unit_code_ids unboxed id)
              && Nat.eqb (length rd)
                   (length (unarize (cm_result_arity metadata)))
              && returns_ok C (ap_continuation ap) rd
            | _, _ => false
            end
       | _, _ => false
       end
  | _, _ => false
  end.

(* A call of [repr_call_o] that enters no code of [up], or a call of
   [up_call]. *)
Definition repr_call_p (C : finite_map (list decision * bool))
    (ap : apply_expr) : bool :=
  (repr_call_o F sol cannot_change code_deps unit_code_ids codes unboxed
     changed my_closures nr reach rem C ap
   && avoids_up ap)
  || up_call C ap.

(* [repr_expr_o], [repr_handler_o], [repr_binding_o] and [repr_code_o] of
   FlambdaReaperUnboxingRefinesClosuresOverSpec.v, with [repr_call_p], the
   parameters of code as [code_params_p] says, and the decisions of the
   parameters of code of [up] that changes its calling convention not all
   decided. *)
Fixpoint repr_expr_p (kinds : finite_map flambda_kind)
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
    && repr_expr_p ((x, kind) :: kinds) C body
  | Let_static bindings body =>
    forallb repr_binding_p bindings && repr_expr_p kinds C body
  | Let_cont_non_recursive k h body =>
    let ds := handler_decisions true sol unboxed (handler_is_exn_handler h) h in
    repr_handler_p kinds C ds h
    && repr_expr_p kinds ((k, (normed ds, true)) :: C) body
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
         repr_handler_p kinds C' (handler_decisions true sol unboxed false h)
           h)
      handlers
    && repr_expr_p kinds C' body
  | Apply ap => repr_call_p C ap
  | Apply_cont ac => apply_cont_ok_w unboxed changed C ac
  | Switch scrutinee arms =>
    plain_c scrutinee
    && forallb (fun '(_, ac) => apply_cont_ok_w unboxed changed C ac) arms
  | Invalid => true
  end
with repr_handler_p (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (ds : list decision)
    (h : continuation_handler) {struct h} : bool :=
  match h with
  | Handler params metadata handler =>
    Nat.eqb (length params) (length (hm_params_kinds metadata))
    && forallb kind_ok (hm_params_kinds metadata)
    && forallb decided (normed ds)
    && forallb (fun x => plain_c (Var x)) params
    && repr_expr_p (rev (combine params (hm_params_kinds metadata)) ++ kinds)
         C handler
  end
with repr_binding_p (binding : static_binding) {struct binding} : bool :=
  match binding with
  | Bind_code id c => repr_code_p id c
  | Bind_deleted_code _ => true
  | Bind_symbol _ (Static_const_block _ fields) => forallb plain_c fields
  | Bind_symbol _ _ => false
  end
with repr_code_p (id : code_id) (c : code) {struct c} : bool :=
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
    && code_params_p id metadata params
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
         && repr_expr_p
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
              && repr_expr_p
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
Definition repr_params_unboxing_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (reach : bool -> variable -> code_id -> bool) (rem : code_id -> bool)
    (e : expr) : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  repr_expr_p F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    (unit_changed_representations is_local F T dominated to_unbox tcr e)
    (bound_code_my_closures e) nr reach rem up [] [] e
  && check_unboxed_uses F T unboxed.

(* The flow and the code of what is left of an over-application being read
   off the facts [F1] and the tables [T1] of the first rebuilt unit. *)
Definition repr_flow_params_nr (nr up : code_id -> bool)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  repr_params_unboxing_nr nr up is_local F T cannot_change code_deps
    dominated to_unbox tcr (flow_reach2 F1 T1) (rem_reach F1 T1) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The fragment holds that of
   FlambdaReaperUnboxingRefinesClosuresOverSpec.v, with no code that may
   unbox its parameters. *)
Definition repr_params_holds_over_statement : Prop :=
  ∀ (nr : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    repr_over_unboxing_nr nr is_local F T cannot_change code_deps dominated
      to_unbox tcr reach rem e
    = true ->
    repr_params_unboxing_nr nr (fun _ => false) is_local F T cannot_change
      code_deps dominated to_unbox tcr reach rem e
    = true.

Definition rebuild_repr_params_refines_cc_statement : Prop :=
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
    repr_flow_params_nr nr up is_local (traverse_unit flag u e) T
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

Definition rebuild_repr_params_observably_statement : Prop :=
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
    repr_flow_params_nr nr up is_local (traverse_unit flag u e) T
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
Definition rebuild_repr_params_local_statement : Prop :=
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
    repr_flow_params_nr nr up is_local (traverse_unit flag u e) T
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

(* ======================================================================== *)
(* With types                                                               *)
(* ======================================================================== *)

(* The rebuild with unboxing and changes of representation of the reaper
   with types in the mode of the fix refines the rebuild with types and
   changes of calling convention, with no set of closures given to the
   rewriting, on the wider fragment, with the premises of
   [rebuild_repr_wraps_with_types_refines_cc_statement]
   (FlambdaReaperUnboxingRefinesClosuresWrapsSpec.v). *)
Definition rebuild_repr_params_with_types_refines_cc_statement : Prop :=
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
    repr_flow_params_nr nr up is_local (traverse_unit flag u e) T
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
Definition rebuild_repr_params_with_types_local_statement : Prop :=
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
    repr_flow_params_nr nr up is_local (traverse_unit flag u e) T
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
Definition rebuild_repr_params_with_types_observably_statement : Prop :=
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
    repr_flow_params_nr nr up is_local (traverse_unit flag u e) T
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
(* The example                                                              *)
(* ======================================================================== *)

Module ParamsExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition add (a b : simple) : named :=
  Prim (Binary (Int_arith Standard_tagged_immediate Add)) [a; b].

(* The code 54 of TwoFieldsExample, which also reads the field 0 of its
   parameter. *)
Definition code_54 : code :=
  Code [40] 41 3 4 (make_code_metadata [Singleton Value] [Singleton Value])
    (Let 45 Value (Project_value_slot_from 70 80 (Var 41))
       (Let 46 Value (load 0 (Var 45))
          (Let 47 Value (load 1 (Var 45))
             (Let 48 Value (add (Var 46) (Var 47))
                (Let 50 Value (load 0 (Var 40))
                   (Let 49 Value (add (Var 48) (Var 50))
                      (return_to 3 [Var 49]))))))).

Definition call (args : list simple) (a : arity) : apply_expr :=
  {| ap_callee := Var 60; ap_call_kind := Direct 54; ap_args := args;
     ap_continuation := 1; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := a;
     ap_return_arity := a |}.

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 11 Value (make_block [int 32; int 5])
          (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
             (Apply (call [Var 11] [Singleton Value]))))).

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

(* The metadata of the code in both rebuilds, and the arity of the
   call. *)
Definition arity1 : arity := [Unboxed_product [Singleton Value]].

Definition metadata1 : code_metadata :=
  {| cm_params_arity := arity1;
     cm_params_subkinds := [];
     cm_result_arity := arity1;
     cm_result_subkinds := [];
     cm_is_tupled := false;
     cm_is_stub := false |}.

(* The unit rebuilt with the change of calling conventions alone: the
   field 1 of [x11], which nothing reads, is poison. *)
Definition first_rebuilt : expr :=
  Let_static
    [Bind_code 54
       (Code [40] 41 3 4 metadata1
          (Let 45 Value (Project_value_slot_from 70 80 (Var 41))
             (Let 46 Value (load 0 (Var 45))
                (Let 47 Value (load 1 (Var 45))
                   (Let 48 Value (add (Var 46) (Var 47))
                      (Let 50 Value (load 0 (Var 40))
                         (Let 49 Value (add (Var 48) (Var 50))
                            (return_to 3 [Var 49]))))))))]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 11 Value (make_block [int 32; Const (Poison Value)])
          (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
             (Apply (call [Var 11] arity1))))).

(* The rebuild in the mode of the fix: the parameter of the code is the
   variable 63 of the field 0 of [x40], which it reads in place of the
   load; [x10] is the variables 65 and 66, the new slots 81 and 82 of the
   set, which the code reads into the variables 61 and 62 of the fields
   of [x45]; [x11] is the variable 67, given to the call. *)
Definition rebuilt : expr :=
  Let_static
    [Bind_code 54
       (Code [63] 41 3 4 metadata1
          (Let 62 Value (Project_value_slot_from 83 82 (Var 41))
             (Let 61 Value (Project_value_slot_from 83 81 (Var 41))
                (Let 46 Value (Simple (Var 61))
                   (Let 47 Value (Simple (Var 62))
                      (Let 48 Value (add (Var 46) (Var 47))
                         (Let 50 Value (Simple (Var 63))
                            (Let 49 Value (add (Var 48) (Var 50))
                               (return_to 3 [Var 49])))))))))]
    (Let 66 Value (Simple (int 8))
       (Let 65 Value (Simple (int 7))
          (Let 67 Value (Simple (int 32))
             (Let 60 Value
                (Closure_of_set 83 [(83, 54)] [(81, Var 65); (82, Var 66)])
                (Apply (call [Var 67] arity1)))))).

(* The first rebuilt unit, analysed again. *)
Definition facts1 : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface first_rebuilt.

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match FlambdaReaperLeast.compute_least no_local facts1 40 with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

End ParamsExample.

(* ======================================================================== *)
(* The statement                                                            *)
(* ======================================================================== *)

Definition repr_params_example_statement : Prop :=
  (∀ (nr : code_id -> bool) (reach : bool -> variable -> code_id -> bool)
     (rem : code_id -> bool),
     repr_over_unboxing_nr nr Examples.no_local ParamsExample.facts
       ParamsExample.tables [] ParamsExample.code_deps
       ParamsExample.dominated ParamsExample.to_unbox ParamsExample.tcr reach
       rem ParamsExample.unit_expr
     = false)
  ∧ repr_flow_params_nr (fun _ => false) (fun id => Pos.eqb id 54)
      Examples.no_local ParamsExample.facts ParamsExample.tables []
      ParamsExample.code_deps ParamsExample.dominated ParamsExample.to_unbox
      ParamsExample.tcr ParamsExample.facts1 ParamsExample.tables1
      ParamsExample.unit_expr
    = true
  ∧ check_unboxed_reads ParamsExample.facts ParamsExample.tables
      ParamsExample.dominated ParamsExample.to_unbox
    = true
  ∧ first_rebuild Auto Examples.interface ParamsExample.unit_expr
      ParamsExample.tables [] true
    = ParamsExample.first_rebuilt
  ∧ rebuild_unit_unbox_repr_fixed Examples.no_local ParamsExample.facts
      ParamsExample.tables [] ParamsExample.code_deps ParamsExample.dominated
      ParamsExample.to_unbox ParamsExample.tcr true ParamsExample.unit_expr
    = ParamsExample.rebuilt
  ∧ run 40
      (State ParamsExample.unit_expr [] [] empty_static_env empty_heap
         no_reads)
    = Exit 1%positive [Value_const (Tagged_immediate 47%Z)] [] []
  ∧ run 40
      (State ParamsExample.rebuilt [] [] empty_static_env empty_heap no_reads)
    = Exit 1%positive [Value_const (Tagged_immediate 47%Z)] [] []
  ∧ program_refines ParamsExample.first_rebuilt ParamsExample.rebuilt
  ∧ program_refines_observably ParamsExample.unit_expr ParamsExample.rebuilt.

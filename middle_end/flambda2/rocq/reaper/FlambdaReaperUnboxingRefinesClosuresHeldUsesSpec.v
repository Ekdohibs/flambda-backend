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
(* Changed closures held in fields of blocks, with the uses of the
   carriers derived from the analysis: the fragment of
   FlambdaReaperUnboxingRefinesClosuresHeldSpec.v without three of its
   checks of uses.

   This file is to be reviewed: the fragment ([block_fields_ok_d],
   [held_let_ok_d], [repr_expr_hd], [repr_held_d_unboxing_nr],
   [repr_flow_held_d_nr]) and the statements. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresHeldUsesProofs.v and
   FlambdaReaperUnboxingRefinesClosuresHeldRebuildProofs.v, which need no
   review.

   [repr_expr_h] asks that both rebuilds keep the changed name of a field
   of shape [Some r], the carrier that a [Let] aliases and the carrier
   that a load reads, each checked by its use in the solution
   ([used_in]). [repr_expr_hd] drops these three checks; it keeps that
   the field of shape [Some r] is used ([field_used]). The uses come from
   the tables, closed under the rules: where the name bound by the alias
   or the load is used, so is the carrier it reads ([has_usage_alias],
   [has_usage_accessor]), and where it is not, both rebuilds remove the
   [Let]; where the field of shape [Some r] is used, its changed name is,
   if the table of the uses of fields is the one the rules give
   ([field_used_exact]: the field is read into a name with a use, which
   the changed name then flows to, or the block has any use, which its
   fields then have). So the statements of
   FlambdaReaperUnboxingRefinesClosuresHeldSpec.v that check that table
   hold on the wider fragment with the same premises, and those that do
   not take it as a premise.

   That a field of shape [Some r] is used is still checked: a field that
   nothing reads is poison in both rebuilds, and the relation of the
   rebuilds relates at [Some r] closures of the set, not poison. A shape
   given with [Some r] at a field that nothing reads is a shape the
   analysis does not give; with the shapes given rather than computed,
   that check stays.

   [repr_held_within_held_d_statement]: the fragment holds that of
   FlambdaReaperUnboxingRefinesClosuresHeldSpec.v.

   [rebuild_repr_held_d_refines_cc_statement],
   [rebuild_repr_held_d_observably_statement],
   [rebuild_repr_held_d_local_statement] and their [_with_types] forms:
   the statements of FlambdaReaperUnboxingRefinesClosuresHeldSpec.v with
   [repr_flow_held_d_nr] for [repr_flow_held_nr]; the [refines_cc] forms
   take [check_field_used_exact] as a premise, as the others do. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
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
  FlambdaReaperUnboxingRefinesClosuresParamsSpec
  FlambdaReaperUnboxingRefinesClosuresUpSpec
  FlambdaReaperUnboxingRefinesClosuresFieldsSpec
  FlambdaReaperUnboxingRefinesClosuresHeldSpec.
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
Variable my_closures : finite_map variable.
Variable nr : code_id -> bool.
Variable up : code_id -> bool.
Variable callp : finite_map (list decision * bool) -> apply_expr -> bool.
(* The carriers and their shapes. *)
Variable held : finite_map shape.
(* The continuations some of whose parameters may be carriers, and the
   shapes of the parameters that the rebuilds keep. *)
Variable held_conts : finite_map pshapes.

Local Abbreviation plain_c := (plain_c unboxed changed).
Local Abbreviation changed_name := (changed_name changed).
Local Abbreviation not_changed := (not_changed changed).
Local Abbreviation not_held := (not_held held).
Local Abbreviation no_held := (no_held held).
Local Abbreviation not_held_cont := (not_held_cont held_conts).
Local Abbreviation kshapes := (kshapes held_conts).
Local Abbreviation params_fit_b := (params_fit_b held).
Local Abbreviation held_apply_cont_ok :=
  (held_apply_cont_ok sol unboxed changed held held_conts).

(* [block_fields_ok] of FlambdaReaperUnboxingRefinesClosuresHeldSpec.v
   without the use of the changed name of a field of shape [Some r]. *)
Fixpoint block_fields_ok_d (kinds : finite_map flambda_kind) (x : variable)
    (i : nat) (shs : shape) (args : list simple) {struct args} : bool :=
  match args with
  | [] => true
  | s :: args =>
    plain_simple unboxed s && not_held s
    && match hd None shs with
       | None =>
         not_changed s
         || negb (field_used sol (Node_variable x) (Field_block i Value))
       | Some r =>
         match s with
         | Var y =>
           repr_option_eqb (changed_name (Node_variable y)) (Some r)
           && field_used sol (Node_variable x) (Field_block i Value)
         | Symbol _ | Const _ => false
         end
       end
    && block_fields_ok_d kinds x (S i) (tl shs) args
  end.

(* [held_let_ok] without the use of the carrier aliased or read from. *)
Definition held_let_ok_d (kinds : finite_map flambda_kind) (x : variable)
    (d : named) : bool :=
  match lookup x held with
  | Some shs =>
    match d with
    | Prim (Variadic (Make_block (Block_kind_values _))) args =>
      block_fields_ok_d kinds x 0 shs args
    | Simple (Var y) =>
      match lookup y held with
      | Some shs' => shapes_eqb shs' shs
      | None => false
      end
    | _ => false
    end
  | None =>
    match d with
    | Prim (Unary (Block_load _ _ field)) [Var y] =>
      match lookup y held with
      | Some shs =>
        match nth (Z.to_nat field) shs None with
        | None => plain_c (Var x)
        | Some r =>
          repr_option_eqb (changed_name (Node_variable x)) (Some r)
          && plain_simple unboxed (Var x)
        end
      | None => false
      end
    | _ => false
    end
  end.

(* [repr_expr_h] of FlambdaReaperUnboxingRefinesClosuresHeldSpec.v with
   [held_let_ok_d]. *)
Fixpoint repr_expr_hd (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (e : expr) {struct e} : bool :=
  match e with
  | Let x kind d body =>
    kind_ok kind
    && (no_held (x :: variables_in_named d)
        && match fields_of unboxed x, changed_name (Node_variable x) with
           | Some fields, None =>
             (unboxed_binding_ok unboxed sol kinds x kind d fields
              && no_changed changed d)
             || unboxed_slot_read_ok unboxed changed x kind d fields
           | None, None =>
             (plain_binding_ok unboxed x kind d && no_changed changed d)
             || plain_set_ok unboxed changed x d body
             || plain_slot_read_ok unboxed changed d
           | None, Some r =>
             changed_set_ok F sol unboxed changed x kind d body r
           | Some _, Some _ => false
           end
        || held_let_ok_d kinds x d)
    && repr_expr_hd ((x, kind) :: kinds) C body
  | Let_static bindings body =>
    forallb
      (repr_binding_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp)
      bindings
    && no_held (flat_map variables_in_binding bindings)
    && forallb not_held_cont (flat_map continuations_in_binding bindings)
    && repr_expr_hd kinds C body
  | Let_cont_non_recursive k h body =>
    let ds := handler_decisions true sol unboxed (handler_is_exn_handler h) h in
    repr_handler_hd kinds C k ds h
    && repr_expr_hd kinds ((k, (normed ds, true)) :: C) body
  | Let_cont_recursive handlers body =>
    let C' :=
      map
        (fun '(k, h) =>
           (k, (normed (handler_decisions true sol unboxed false h), true)))
        handlers
      ++ C
    in
    forallb
      (fun '(k, h) =>
         repr_handler_hd kinds C' k
           (handler_decisions true sol unboxed false h) h)
      handlers
    && repr_expr_hd kinds C' body
  | Apply ap =>
    no_held (variables_in_apply ap)
    && not_held_cont (ap_continuation ap)
    && not_held_cont (ap_exn_continuation ap)
    && callp C ap
  | Apply_cont ac => held_apply_cont_ok kinds C ac
  | Switch scrutinee arms =>
    plain_c scrutinee && not_held scrutinee
    && forallb (fun '(_, ac) => held_apply_cont_ok kinds C ac) arms
  | Invalid => true
  end
with repr_handler_hd (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (k : continuation)
    (ds : list decision) (h : continuation_handler) {struct h} : bool :=
  match h with
  | Handler params metadata handler =>
    Nat.eqb (length params) (length (hm_params_kinds metadata))
    && forallb kind_ok (hm_params_kinds metadata)
    && forallb decided (normed ds)
    && forallb (fun x => plain_c (Var x)) params
    && params_fit_b (kshapes k) (filter_kept (map is_kept_decision ds) params)
    && repr_expr_hd (rev (combine params (hm_params_kinds metadata)) ++ kinds)
         C handler
  end.

End Fragment.

(* [repr_held_unboxing_nr] with [repr_expr_hd]. *)
Definition repr_held_d_unboxing_nr (nr up : code_id -> bool)
    (held : finite_map shape) (held_conts : finite_map pshapes)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (reach : bool -> variable -> code_id -> bool) (rem : code_id -> bool)
    (e : expr) : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  let changed :=
    unit_changed_representations is_local F T dominated to_unbox tcr e
  in
  repr_expr_hd F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    changed (bound_code_my_closures e) nr up
    (repr_call_u F (solution_of_tables T) (fun n => mem_node n cannot_change)
       code_deps (static_names code_ids_bound e) (bound_code_metadata e)
       unboxed changed (bound_code_my_closures e) nr reach rem up)
    held held_conts [] [] e
  && check_unboxed_uses F T unboxed
  && held_names_ok F (solution_of_tables T) code_deps (bound_code_metadata e)
       unboxed changed held held_conts e.

(* The flow and the code of what is left of an over-application being read
   off the facts [F1] and the tables [T1] of the first rebuilt unit. *)
Definition repr_flow_held_d_nr (nr up : code_id -> bool)
    (held : finite_map shape) (held_conts : finite_map pshapes)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  repr_held_d_unboxing_nr nr up held held_conts is_local F T cannot_change
    code_deps dominated to_unbox tcr (flow_reach2 F1 T1) (rem_reach F1 T1) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The fragment holds that of
   FlambdaReaperUnboxingRefinesClosuresHeldSpec.v. *)
Definition repr_held_within_held_d_statement : Prop :=
  ∀ (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes) (is_local : field -> bool)
    (F : facts) (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    repr_held_unboxing_nr nr up held held_conts is_local F T cannot_change
      code_deps dominated to_unbox tcr reach rem e
    = true ->
    repr_held_d_unboxing_nr nr up held held_conts is_local F T
      cannot_change code_deps dominated to_unbox tcr reach rem e
    = true.

(* [rebuild_repr_held_refines_cc_statement] with [repr_flow_held_d_nr]
   for [repr_flow_held_nr], and the use of the fields of the table checked
   ([check_field_used_exact]). *)
Definition rebuild_repr_held_d_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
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
    repr_flow_held_d_nr nr up held held_conts is_local (traverse_unit flag u e)
      T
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

(* The same up to observation. *)
Definition rebuild_repr_held_d_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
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
    repr_flow_held_d_nr nr up held held_conts is_local (traverse_unit flag u e)
      T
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
Definition rebuild_repr_held_d_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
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
    repr_flow_held_d_nr nr up held held_conts is_local (traverse_unit flag u e)
      T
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

(* [rebuild_repr_held_with_types_refines_cc_statement] with
   [repr_flow_held_d_nr] for [repr_flow_held_nr], and the use of the
   fields of the table checked. *)
Definition rebuild_repr_held_d_with_types_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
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
    repr_flow_held_d_nr nr up held held_conts is_local (traverse_unit flag u e)
      T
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

(* The same up to observation, with local fields. *)
Definition rebuild_repr_held_d_with_types_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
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
    repr_flow_held_d_nr nr up held held_conts is_local (traverse_unit flag u e)
      T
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
Definition rebuild_repr_held_d_with_types_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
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
    repr_flow_held_d_nr nr up held held_conts is_local (traverse_unit flag u e)
      T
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

(* FieldsExample of FlambdaReaperUnboxingRefinesClosuresFieldsSpec.v with
   a block [x16] of the closure [x60] and of 3, and a load [x17] of its
   field 1, neither used: both rebuilds remove them. [x16] is a carrier of
   shape [[None; None]] (nothing reads its field 0), and the load reads a
   carrier that has no use. *)
Module UsesExample.

Import FlambdaReaperUnboxing.Examples FieldsExample.
Local Open Scope positive_scope.

Definition unit_expr : expr :=
  Let_static [Bind_code 54 code_54]
    (Let 10 Value (make_block [int 7; int 8])
       (Let 60 Value (Closure_of_set 70 [(70, 54)] [(80, Var 10)])
          (Let_cont_non_recursive 20
             (Handler [21] (make_handler_metadata [Value])
                (Let 13 Value (load 0 (Var 21))
                   (Apply (call [Singleton Value]))))
             (Let 11 Value (make_block [Var 60])
                (Let 12 Value (make_block [Var 60; int 0])
                   (Let 16 Value (make_block [Var 60; int 3])
                      (Let 17 Value (load 1 (Var 16))
                         (Switch (Const (Naked_immediate 0))
                            [(0%Z, to 20 [Var 11]);
                             (1%Z, to 20 [Var 12])])))))))).

Definition facts : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface unit_expr.

Definition tables : FlambdaReaperGraphSpec.tables :=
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

Definition tables1 : FlambdaReaperGraphSpec.tables :=
  match
    FlambdaReaperLeast.compute_least no_local
      (traverse_unit Auto interface
         (first_rebuild Auto interface unit_expr tables [] true))
      40
  with
  | Some T => T
  | None => FlambdaReaperLeast.empty_tables
  end.

(* The carriers of [HeldExample], and [x16]. *)
Definition held : finite_map shape :=
  [(11, [Some HeldExample.r]); (12, [Some HeldExample.r]);
   (21, [Some HeldExample.r]); (16, [None; None])].

End UsesExample.

(* The example is of the fragment, and not of that of
   FlambdaReaperUnboxingRefinesClosuresHeldSpec.v. *)
Definition repr_held_d_example_statement : Prop :=
  repr_flow_held_d_nr (fun _ => false) (fun _ => false) UsesExample.held
    HeldExample.held_conts Examples.no_local
    (traverse_unit Auto Examples.interface UsesExample.unit_expr)
    UsesExample.tables []
    (unit_code_deps Auto Examples.interface UsesExample.unit_expr)
    UsesExample.dominated UsesExample.to_unbox UsesExample.tcr
    (traverse_unit Auto Examples.interface
       (first_rebuild Auto Examples.interface UsesExample.unit_expr
          UsesExample.tables [] true))
    UsesExample.tables1 UsesExample.unit_expr
  = true
  ∧ repr_flow_held_nr (fun _ => false) (fun _ => false) UsesExample.held
      HeldExample.held_conts Examples.no_local
      (traverse_unit Auto Examples.interface UsesExample.unit_expr)
      UsesExample.tables []
      (unit_code_deps Auto Examples.interface UsesExample.unit_expr)
      UsesExample.dominated UsesExample.to_unbox UsesExample.tcr
      (traverse_unit Auto Examples.interface
         (first_rebuild Auto Examples.interface UsesExample.unit_expr
            UsesExample.tables [] true))
      UsesExample.tables1 UsesExample.unit_expr
    = false.

(* The rebuilt unit refines the first rebuild, and the unit up to
   observation, by the statements; the unit exits with 47. *)
Definition repr_held_d_example_instance_statement : Prop :=
  run 40
    (State UsesExample.unit_expr [] [] empty_static_env empty_heap no_reads)
  = Exit 1%positive [Value_const (Tagged_immediate 47%Z)] [] []
  ∧ program_refines
      (first_rebuild Auto Examples.interface UsesExample.unit_expr
         UsesExample.tables [] true)
      (rebuild_unit_unbox_repr_fixed Examples.no_local
         (traverse_unit Auto Examples.interface UsesExample.unit_expr)
         UsesExample.tables []
         (unit_code_deps Auto Examples.interface UsesExample.unit_expr)
         UsesExample.dominated UsesExample.to_unbox UsesExample.tcr true
         UsesExample.unit_expr)
  ∧ program_refines_observably UsesExample.unit_expr
      (rebuild_unit_unbox_repr_fixed Examples.no_local
         (traverse_unit Auto Examples.interface UsesExample.unit_expr)
         UsesExample.tables []
         (unit_code_deps Auto Examples.interface UsesExample.unit_expr)
         UsesExample.dominated UsesExample.to_unbox UsesExample.tcr true
         UsesExample.unit_expr).

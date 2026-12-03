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

(* Changed closures held in fields of blocks: a fragment wider than that of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v, in which a block may be
   made of closures of sets that change their representation.

   This file is to be reviewed: the fragment ([repr_expr_h],
   [held_let_ok], [held_apply_cont_ok], [repr_held_unboxing_nr],
   [repr_flow_held_nr]) and the statements. The proofs are in
   FlambdaReaperUnboxingRefinesClosuresHeldProofs.v and
   FlambdaReaperUnboxingRefinesClosuresHeldRebuildProofs.v, which need no
   review.

   A block made of a closure of a set that changes its representation
   holds, in the rebuild with unboxing, the closure of the new
   representation. A name bound to such a block is a carrier: [held]
   gives the carriers and the shapes of the fields of their blocks, each
   [None] (the same value in both rebuilds) or [Some r] (closures of a set
   of representation [r]); a field past the end of a shape is [None].
   [held_conts] gives the continuations some of whose parameters may be
   carriers, with the shapes of the parameters that the rebuilds keep
   ([None] for a plain parameter); the other continuations have none.
   Shapes are compared up to fields and parameters [None] at their end.

   [repr_expr_h] is [repr_expr_g] of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v, its code that of
   [repr_expr_g] with no carrier, and:
   - a [Let] of [repr_expr_g] has no carrier among its variable and the
     names it reads; a [Let] of [held_let_ok] binds a carrier to a block
     of plain and changed names whose fields fit its shape, binds a
     carrier to a carrier of the same shape, or loads from a carrier a
     plain name (a field of shape [None]) or a changed name of the
     representation of the field (a field of shape [Some r]). A field of
     shape [Some r] is a changed name of representation [r] that the
     rebuilds keep (the field and the name are used); a field of shape
     [None] is plain, or is a changed name in a field that nothing reads,
     which both rebuilds make poison. The carrier read from, or aliased,
     is used, so that the rebuilds keep it;
   - a handler has parameters plain or carriers, those that its decisions
     keep of the shapes of its continuation; an unused parameter, which
     the decisions delete, is removed from the handler and from the
     arguments given to it in both rebuilds;
   - an [Apply_cont] and the arms of a [Switch] give a continuation, of
     the arguments that its decisions keep, carriers of the shapes of its
     parameters, used, and plain names elsewhere ([held_apply_cont_ok]);
     a continuation that is not bound in the term (an exit) has no
     carrier among its parameters, so that the arguments of an exit are
     the same in both rebuilds;
   - a call has no carrier among its callee and arguments, and returns to
     and raises to continuations none of whose parameters is a carrier;
     a switch reads no carrier;
   - the code of the unit, of [repr_expr_g], holds no carrier and no
     continuation of [held_conts].
   [repr_held_unboxing_nr] adds that a carrier is a name of the unit,
   neither unboxed nor changed nor the variable of an unboxed field, and
   that a continuation of [held_conts] is one of the unit that is not
   live at its start (it is bound where it is applied).

   [repr_held_holds_up_statement]: with no carrier, the fragment holds
   that of FlambdaReaperUnboxingRefinesClosuresUpSpec.v.

   [rebuild_repr_held_refines_cc_statement],
   [rebuild_repr_held_observably_statement],
   [rebuild_repr_held_local_statement] and their [_with_types] forms: the
   statements of FlambdaReaperUnboxingRefinesClosuresUpSpec.v with
   [repr_flow_held_nr] for [repr_flow_up_nr], for any carriers and
   continuations of carriers. With no carrier they are those statements,
   by the first statement.

   [repr_held_example_statement]: FieldsExample of
   FlambdaReaperUnboxingRefinesClosuresFieldsSpec.v, which is not of
   [repr_flow_up_nr], is of the fragment, the blocks [x11] and [x12] and
   the parameter [x21] of the handler 20 being carriers of shape
   [[Some r]], [r] the representation of the set of [x60].
   [repr_held_example_instance_statement]: the other premises of the
   statements hold of it, and the rebuilt unit refines the first rebuild,
   and the unit up to observation, by the statements.

   What is left out: carriers of carriers (blocks of blocks of changed
   closures), carriers given to calls or held in static blocks or slots
   of sets, carriers in code, and the rest of what
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v leaves out. *)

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
  FlambdaReaperUnboxingRefinesClosuresFieldsSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaStaticsInScopeSpec.
Import ListNotations.

(* ======================================================================== *)
(* Shapes                                                                   *)
(* ======================================================================== *)

(* The shape of a carrier: the shapes of the fields of its blocks. *)
Definition shape : Type := list (option closure_repr).

(* The shapes of the parameters of a continuation. *)
Definition pshapes : Type := list (option shape).

(* Shapes equal up to fields [None] at their end. *)
Definition shapes_eqb (shs shs' : shape) : bool :=
  forallb (fun n => repr_option_eqb (nth n shs None) (nth n shs' None))
    (seq 0 (Nat.max (length shs) (length shs'))).

Definition pshape_eqb (o o' : option shape) : bool :=
  match o, o' with
  | None, None => true
  | Some shs, Some shs' => shapes_eqb shs shs'
  | _, _ => false
  end.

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

(* A simple that is no carrier. *)
Definition not_held (s : simple) : bool :=
  match s with
  | Var x => is_none (lookup x held)
  | Symbol _ | Const _ => true
  end.

Definition no_held (zs : list variable) : bool :=
  forallb (fun z => is_none (lookup z held)) zs.

Definition kshapes (k : continuation) : pshapes :=
  match lookup k held_conts with
  | Some os => os
  | None => []
  end.

(* A variable used, at its kind in [kinds], as the rebuilds read it
   (FlambdaReaperRebuild.kind_of_variable). *)
Definition used_in (kinds : finite_map flambda_kind) (x : variable) : bool :=
  is_var_used sol x
    (match lookup x kinds with Some kind => kind | None => Value end).

(* The fields [args] of a block of the carrier [x], from field [i], at the
   shapes [shs]. *)
Fixpoint block_fields_ok (kinds : finite_map flambda_kind) (x : variable)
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
           && used_in kinds y
         | Symbol _ | Const _ => false
         end
       end
    && block_fields_ok kinds x (S i) (tl shs) args
  end.

(* The [Let]s of carriers: of a carrier to a block or to a carrier, or of a
   plain or changed name to a load from a carrier. *)
Definition held_let_ok (kinds : finite_map flambda_kind) (x : variable)
    (d : named) : bool :=
  match lookup x held with
  | Some shs =>
    match d with
    | Prim (Variadic (Make_block (Block_kind_values _))) args =>
      block_fields_ok kinds x 0 shs args
    | Simple (Var y) =>
      match lookup y held with
      | Some shs' => shapes_eqb shs' shs && used_in kinds y
      | None => false
      end
    | _ => false
    end
  | None =>
    match d with
    | Prim (Unary (Block_load _ _ field)) [Var y] =>
      match lookup y held with
      | Some shs =>
        used_in kinds y
        && match nth (Z.to_nat field) shs None with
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

(* Parameters kept [ps] of the shapes [os]. *)
Fixpoint params_fit_b (os : pshapes) (ps : list variable) {struct ps}
    : bool :=
  match ps with
  | [] => true
  | p :: ps =>
    pshape_eqb (hd None os) (lookup p held) && params_fit_b (tl os) ps
  end.

(* Arguments kept [args] that fit the shapes [os]: a used carrier of the
   same shape where a shape is [Some], no carrier elsewhere. *)
Fixpoint args_fit_b (kinds : finite_map flambda_kind) (os : pshapes)
    (args : list simple) {struct args} : bool :=
  match args with
  | [] => true
  | s :: args =>
    match hd None os, s with
    | None, _ => not_held s
    | Some shs, Var y =>
      match lookup y held with
      | Some shs' => shapes_eqb shs' shs && used_in kinds y
      | None => false
      end
    | Some _, (Symbol _ | Const _) => false
    end
    && args_fit_b kinds (tl os) args
  end.

(* An [Apply_cont] of [apply_cont_ok_w] whose arguments kept fit the shapes
   of the parameters of its continuation. *)
Definition held_apply_cont_ok (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (ac : apply_cont) : bool :=
  apply_cont_ok_w unboxed changed C ac
  && args_fit_b kinds (kshapes (ac_continuation ac))
       match lookup (ac_continuation ac) C with
       | Some (ds, _) => filter_kept (map is_kept_decision ds) (ac_args ac)
       | None => ac_args ac
       end.

Definition not_held_cont (k : continuation) : bool :=
  negb (among k (map fst held_conts)).

Fixpoint repr_expr_h (kinds : finite_map flambda_kind)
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
        || held_let_ok kinds x d)
    && repr_expr_h ((x, kind) :: kinds) C body
  | Let_static bindings body =>
    forallb
      (repr_binding_g F sol cannot_change code_deps unit_code_ids codes
         unboxed changed my_closures nr up callp)
      bindings
    && no_held (flat_map variables_in_binding bindings)
    && forallb not_held_cont (flat_map continuations_in_binding bindings)
    && repr_expr_h kinds C body
  | Let_cont_non_recursive k h body =>
    let ds := handler_decisions true sol unboxed (handler_is_exn_handler h) h in
    repr_handler_h kinds C k ds h
    && repr_expr_h kinds ((k, (normed ds, true)) :: C) body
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
         repr_handler_h kinds C' k
           (handler_decisions true sol unboxed false h) h)
      handlers
    && repr_expr_h kinds C' body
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
with repr_handler_h (kinds : finite_map flambda_kind)
    (C : finite_map (list decision * bool)) (k : continuation)
    (ds : list decision) (h : continuation_handler) {struct h} : bool :=
  match h with
  | Handler params metadata handler =>
    Nat.eqb (length params) (length (hm_params_kinds metadata))
    && forallb kind_ok (hm_params_kinds metadata)
    && forallb decided (normed ds)
    && forallb (fun x => plain_c (Var x)) params
    && params_fit_b (kshapes k) (filter_kept (map is_kept_decision ds) params)
    && repr_expr_h (rev (combine params (hm_params_kinds metadata)) ++ kinds)
         C handler
  end.

End Fragment.

(* The carriers are names of the unit [e], neither unboxed nor changed nor
   the variables of unboxed fields; the continuations of [held_conts] are
   continuations of the unit, not live at its start. *)
Definition held_names_ok (F : facts) (sol : solution)
    (code_deps : finite_map code_dep) (codes : finite_map code_metadata)
    (unboxed : list (node * unboxed_fields))
    (changed : list (node * closure_repr)) (held : finite_map shape)
    (held_conts : finite_map pshapes) (e : expr) : bool :=
  forallb
    (fun '(x, _) =>
       among x (variables_of e) && is_none (fields_of unboxed x)
       && is_none (changed_of_node changed (Node_variable x))
       && negb
            (among x
               (flat_map (fun '(_, fields) => map fst (fields_leaves fields))
                  unboxed)))
    held
  && forallb
       (fun '(k, _) =>
          among k (continuations_of e)
          && negb (among k (live_conts F sol code_deps codes e)))
       held_conts.

(* The unit [e] is of the fragment, as [repr_up_unboxing_nr] says, with the
   carriers [held] and the continuations [held_conts]. *)
Definition repr_held_unboxing_nr (nr up : code_id -> bool)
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
  repr_expr_h F (solution_of_tables T) (fun n => mem_node n cannot_change)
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
Definition repr_flow_held_nr (nr up : code_id -> bool)
    (held : finite_map shape) (held_conts : finite_map pshapes)
    (is_local : field -> bool) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox tcr : list node)
    (F1 : facts) (T1 : tables) (e : expr) : bool :=
  repr_held_unboxing_nr nr up held held_conts is_local F T cannot_change
    code_deps dominated to_unbox tcr (flow_reach2 F1 T1) (rem_reach F1 T1) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* With no carrier, the fragment holds that of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v. *)
Definition repr_held_holds_up_statement : Prop :=
  ∀ (nr up : code_id -> bool) (is_local : field -> bool) (F : facts)
    (T : tables) (cannot_change : list node)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node) (reach : bool -> variable -> code_id -> bool)
    (rem : code_id -> bool) (e : expr),
    repr_up_unboxing_nr nr up is_local F T cannot_change code_deps dominated
      to_unbox tcr reach rem e
    = true ->
    repr_held_unboxing_nr nr up [] [] is_local F T cannot_change code_deps
      dominated to_unbox tcr reach rem e
    = true.

(* The rebuilt unit refines the first rebuild, and the unit up to
   observation, with the premises of the statements of
   FlambdaReaperUnboxingRefinesClosuresUpSpec.v, [repr_flow_held_nr] for
   [repr_flow_up_nr], and the first rebuilt unit holding no carrier in its
   code. *)
Definition rebuild_repr_held_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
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
    repr_flow_held_nr nr up held held_conts is_local (traverse_unit flag u e)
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
Definition rebuild_repr_held_observably_statement : Prop :=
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
    repr_flow_held_nr nr up held held_conts is_local (traverse_unit flag u e)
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
Definition rebuild_repr_held_local_statement : Prop :=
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
    repr_flow_held_nr nr up held held_conts is_local (traverse_unit flag u e)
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

(* The statements of FlambdaReaperUnboxingRefinesClosuresUpSpec.v with
   types, on the fragment with carriers: the premises of
   [rebuild_repr_up_with_types_refines_cc_statement], with
   [repr_flow_held_nr] for [repr_flow_up_nr], and the first rebuilt unit
   with types holding no carrier in its code. *)
Definition rebuild_repr_held_with_types_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T T1 : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr up : code_id -> bool) (held : finite_map shape)
    (held_conts : finite_map pshapes),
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
    repr_flow_held_nr nr up held held_conts is_local (traverse_unit flag u e)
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
Definition rebuild_repr_held_with_types_local_statement : Prop :=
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
    repr_flow_held_nr nr up held held_conts is_local (traverse_unit flag u e)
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
Definition rebuild_repr_held_with_types_observably_statement : Prop :=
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
    repr_flow_held_nr nr up held held_conts is_local (traverse_unit flag u e)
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

Module HeldExample.

Local Open Scope positive_scope.

(* The representation of the set of [x60] of FieldsExample: the slot 80,
   which holds the block [x10] of two fields, is unboxed into the slots 81
   and 82, and the function slot 70 is renamed 83. *)
Definition r : closure_repr :=
  {| cr_fields :=
       [(Field_value_slot 80,
         Unboxed [(Field_block 0 Value, Not_unboxed 81);
                  (Field_block 1 Value, Not_unboxed 82)])];
     cr_function_slots := [(70, 83)];
     cr_current := 70 |}.

(* The blocks [x11] and [x12], and the parameter [x21] of the handler
   20, hold the closure [x60] in their field 0. *)
Definition held : finite_map shape :=
  [(11, [Some r]); (12, [Some r]); (21, [Some r])].

Definition held_conts : finite_map pshapes := [(20, [Some [Some r]])].

End HeldExample.

Definition repr_held_example_statement : Prop :=
  repr_flow_held_nr (fun _ => false) (fun _ => false) HeldExample.held
    HeldExample.held_conts Examples.no_local FieldsExample.facts
    FieldsExample.tables [] FieldsExample.code_deps FieldsExample.dominated
    FieldsExample.to_unbox FieldsExample.tcr FieldsExample.facts1
    FieldsExample.tables1 FieldsExample.unit_expr
  = true
  ∧ repr_flow_up_nr (fun _ => false) (fun _ => false) Examples.no_local
      FieldsExample.facts FieldsExample.tables [] FieldsExample.code_deps
      FieldsExample.dominated FieldsExample.to_unbox FieldsExample.tcr
      FieldsExample.facts1 FieldsExample.tables1 FieldsExample.unit_expr
    = false.

(* FieldsExample is an instance of the statements, with the carriers of
   [HeldExample]: the premises of [rebuild_repr_held_refines_cc_statement]
   that [repr_held_example_statement] does not state hold of it, and the
   rebuilt unit refines the first rebuild, and the unit up to observation,
   by the statements. *)
Definition repr_held_example_instance_statement : Prop :=
  in_flow_fragment FieldsExample.unit_expr = true
  ∧ check_closed Examples.no_local FieldsExample.facts FieldsExample.tables
    = true
  ∧ in_heap_fragment
      (first_rebuild Auto Examples.interface FieldsExample.unit_expr
         FieldsExample.tables [] true)
    = true
  ∧ check_closed Examples.no_local FieldsExample.facts1 FieldsExample.tables1
    = true
  ∧ check_local_reads_used Examples.no_local FieldsExample.facts1
      FieldsExample.tables1
    = true
  ∧ check_unboxed_reads FieldsExample.facts FieldsExample.tables
      FieldsExample.dominated FieldsExample.to_unbox
    = true
  ∧ program_refines
      (first_rebuild Auto Examples.interface FieldsExample.unit_expr
         FieldsExample.tables [] true)
      FieldsExample.rebuilt
  ∧ program_refines_observably FieldsExample.unit_expr FieldsExample.rebuilt.

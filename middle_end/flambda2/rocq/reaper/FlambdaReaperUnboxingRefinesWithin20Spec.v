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

(* A flow of the class that reads the witness with any source of an
   allocation only for code that the first rebuilt unit does not bind, so
   that a unit that both changes the calling convention of its code and
   calls a closure of code that it does not bind is of the class.

   This file is to be reviewed: the flow ([alloc_has_code_b],
   [flow_reach_b], [flow_reach_ub], [flow_reach2_b], [first_bound]), the
   checks ([calls_unboxing_unit_flow3_ret_b_nr],
   [calls_unboxing_unit_never_ret_b_nr]), the statements and the
   examples. The proofs are in
   FlambdaReaperUnboxingRefinesWithin20Proofs.v, which needs no review.

   [alloc_has_code] (FlambdaReaperUnboxingRefinesReachSpec.v) reads an
   allocation whose witness of known arity has any source as one that may
   be of any code. The traversal gives such a witness to a closure of code
   with no code dep ([add_closure_dep]), and only there; so the class
   check [calls_unboxing_unit_flow3_ret_nr]
   (FlambdaReaperUnboxingRefinesWithin16Spec.v) asks, at a call of such a
   closure, every code of the unit to keep its calling convention
   (FlambdaReaperUnboxingRefinesWithin19Spec.v). The proof of the flow
   (FlambdaReaperUnboxingRefinesReachProofs.alloc_reach) reads that
   disjunct only for code with no code dep in the run of the first rebuilt
   unit, and every code that the first rebuilt unit binds has one.
   [alloc_has_code_b F B] reads it only for code not in [B];
   [flow_reach_b], [flow_reach_ub] and [flow_reach2_b] are [flow_reach],
   [flow_reach_u] and [flow_reach2] with it. The checks of the class read
   the flow with [B] the code that the first rebuilt unit binds
   ([first_bound]): an allocation whose witness of known arity has any
   source still brings code that the unit does not bind, and code of the
   unit that the first rebuild deletes (code with no use), but no other.
   The rest of each check is as before: [over_reach] and [rem_reach], and
   the any source of the callee itself, which brings every code (a closure
   of the unit that escapes and comes back reaches the callee so).

   The route is that of the class. The flow of the first rebuilt unit
   with [flow_reach2_b] holds at each call of its run, by the route of
   [alloc_reach]: a closure is at an allocation that may come to its
   variable and has the closure dep of its code, and the closure dep of
   code that the first rebuilt unit binds gives the allocation the witness
   of known arity that names the code. The flow of the unit takes in that
   of the first rebuilt unit, moved and renamed, at the variables with a
   use, as for [flow_reach2] (FlambdaReaperUnboxingRefinesWithin9Spec.v,
   FlambdaReaperUnboxingRefinesWithin14Spec.v), [B] being the same on
   both sides. The rest of the proofs of the class is shared with the
   statements of FlambdaReaperUnboxingRefinesWithin17Spec.v and
   FlambdaReaperUnboxingRefinesWithin18Spec.v, proved once over a flow
   with these two properties.

   - [unit_flow3_ret_in_bound_statement] and
     [unit_never_ret_in_bound_statement]: a unit that passes
     [calls_unboxing_unit_flow3_ret_nr] (or
     [calls_unboxing_unit_never_ret_nr]) passes the new check, for every
     [B]: [flow_reach2_b] brings no more code than [flow_reach2].
   - [bound_positions_flow3_ret_wk_observably_statement],
     [bound_positions_auto_ret_wk_observably_statement] and
     [bound_positions_never_ret_wk_observably_statement]: the statements of
     the class of FlambdaReaperUnboxingRefinesWithin17Spec.v (least tables)
     with the new checks.
   - [sched_bound_positions_flow3_ret_wk_observably_statement],
     [sched_bound_positions_auto_ret_wk_observably_statement] and
     [sched_bound_positions_never_ret_wk_observably_statement]: those of
     FlambdaReaperUnboxingRefinesWithin18Spec.v (tables of the compiler's
     schedule) so.
   - [changed_external_bound_statement]: the units of
     FlambdaReaperUnboxingRefinesWithin19Spec.ChangedExternalExample (code
     20, whose last parameter is deleted, called directly, then the
     closure [x63] of code 99, which the unit does not bind, called with
     each of the four call kinds), with the tables of [inflate], the table
     [cannot_change] derived from them and the renaming [shift] of the
     nodes that the traversal makes from [m 7] on: the first rebuilt unit
     binds code 20 only, so the new flow brings no code of the unit to
     [x63]; the new check passes, and each unit refines its rebuilt unit
     up to observation by
     [sched_bound_positions_auto_ret_wk_observably_statement].
   - [escaping_code_bound_statement]: a unit whose code is bound and whose
     closure escapes ([EscapeExample]: the closure [x13] of code 20 passed
     to the closure [x63] of code 99, which the unit does not bind, whose
     result [x22] is then called with the arguments of code 20). The
     witness of known arity of [x13] has no any source in the facts, that
     of [x63] has one; the result [x22] has any source in the tables, so
     the new flow brings code 20 to it, as the old one does, and the two
     checks agree. The new flow is sound there by the statements above;
     the closure of the unit that escapes reaches the call through the any
     source of the callee, not through a witness. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaWellKindedSpec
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
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec
  FlambdaReaperUnboxingRefinesWithin16Spec FlambdaReaperScheduleSpec
  FlambdaReaperNoLeastSpec FlambdaReaperUnboxingRefinesWithin19Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The flow                                                                 *)
(* ======================================================================== *)

(* [alloc_has_code], reading a witness of known arity with any source as
   one of any code only for code not in [B]. *)
Definition alloc_has_code_b (F1 : facts) (B : list code_id) (a : node)
    (id : code_id) : bool :=
  existsb
    (fun '(b, relation, w) =>
       node_eqb b a
       && field_eqb relation (Field_call_witness Known_arity_code_pointer)
       && (negb (among id B) && mem_node w (f_any_source F1)
           || existsb
                (fun '(w', relation', c) =>
                   node_eqb w' w
                   && field_eqb relation' Field_code_id_of_call_witness
                   && node_eqb c (Node_code_id id))
                (f_constructor F1)))
    (f_constructor F1).

(* [flow_reach] with [alloc_has_code_b]. *)
Definition flow_reach_b (F1 : facts) (T1 : tables) (B : list code_id)
    (f : variable) (id : code_id) : bool :=
  mem_node (Node_variable f) (t_any_source T1)
  || existsb
       (fun '(x, a) =>
          node_eqb x (Node_variable f) && alloc_has_code_b F1 B a id)
       (t_sources T1).

(* [flow_reach_u] with [flow_reach_b]. *)
Definition flow_reach_ub (F1 : facts) (T1 : tables) (B : list code_id)
    (f : variable) (id : code_id) : bool :=
  flow_reach_b F1 T1 B f id
  || existsb
       (fun '(x, a) =>
          node_eqb x (Node_variable f) && alloc_unknown_code F1 a id)
       (t_sources T1).

(* [flow_reach2] with [flow_reach_b]. *)
Definition flow_reach2_b (F1 : facts) (T1 : tables) (B : list code_id)
    (known : bool) : variable -> code_id -> bool :=
  if known then flow_reach_b F1 T1 B else flow_reach_ub F1 T1 B.

(* The code that the first rebuilt unit binds. *)
Definition first_bound (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (preserve_direct_calls : bool) : list code_id :=
  static_names code_ids_of_binding
    (first_rebuild flag u e T cannot_change preserve_direct_calls).

(* ======================================================================== *)
(* The checks                                                               *)
(* ======================================================================== *)

(* [calls_unboxing_unit_flow3_ret_nr] with [flow_reach2_b]. *)
Definition calls_unboxing_unit_flow3_ret_b_nr (nr : code_id -> bool)
    (u : unit_interface) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node)
    (B : list code_id) (e : expr) : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  calls_expr_f3 F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    nr (flow_reach2_b F T B) (over_reach F T) (rem_reach F T) []
    [(unit_return u, (exn_pdescs, true))] e
  && check_unboxed_uses F T unboxed
  && returns_values_to (unit_return u) e.

(* [calls_unboxing_unit_never_ret_nr] with [flow_reach2_b]. *)
Definition calls_unboxing_unit_never_ret_b_nr (nr : code_id -> bool)
    (u : unit_interface) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node)
    (B : list code_id) (e : expr) : bool :=
  let unboxed := fst (unit_unboxed_fields F T dominated to_unbox e) in
  calls_expr_n F (solution_of_tables T) (fun n => mem_node n cannot_change)
    code_deps (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    nr (flow_reach2_b F T B) (over_reach F T) (rem_reach F T) []
    [(unit_return u, (exn_pdescs, true))] e
  && check_unboxed_uses F T unboxed
  && returns_values_to (unit_return u) e.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Definition unit_flow3_ret_in_bound_statement : Prop :=
  ∀ (nr : code_id -> bool) (u : unit_interface) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node)
    (B : list code_id) (e : expr),
    calls_unboxing_unit_flow3_ret_nr nr u F T cannot_change code_deps
      dominated to_unbox e
    = true ->
    calls_unboxing_unit_flow3_ret_b_nr nr u F T cannot_change code_deps
      dominated to_unbox B e
    = true.

Definition unit_never_ret_in_bound_statement : Prop :=
  ∀ (nr : code_id -> bool) (u : unit_interface) (F : facts) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node)
    (B : list code_id) (e : expr),
    calls_unboxing_unit_never_ret_nr nr u F T cannot_change code_deps
      dominated to_unbox e
    = true ->
    calls_unboxing_unit_never_ret_b_nr nr u F T cannot_change code_deps
      dominated to_unbox B e
    = true.

Definition bound_positions_flow3_ret_wk_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)) (slots : slot_kinds),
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
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_ret_b_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox
      (first_bound flag u e T cannot_change preserve_direct_calls) e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition bound_positions_auto_ret_wk_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)) (slots : slot_kinds),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    check_field_used_exact is_local (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map Auto u e T cannot_change preserve_direct_calls r)
         (traverse_unit Auto u
            (first_rebuild Auto u e T cannot_change preserve_direct_calls)))
      (traverse_unit Auto u e) T
    = true ->
    calls_unboxing_unit_flow3_ret_b_nr nr u (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox
      (first_bound Auto u e T cannot_change preserve_direct_calls) e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition bound_positions_never_ret_wk_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)) (slots : slot_kinds),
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
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_ret_b_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      u (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox
      (first_bound flag u e T cannot_change preserve_direct_calls) e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_bound_positions_flow3_ret_wk_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)) (slots : slot_kinds),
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
    renaming_ok r e = true ->
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_ret_b_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox
      (first_bound flag u e T cannot_change preserve_direct_calls) e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition sched_bound_positions_auto_ret_wk_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)) (slots : slot_kinds),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    check_field_used_exact is_local (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    schedule_solution (fun _ => false) (traverse_unit Auto u e) T ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map Auto u e T cannot_change preserve_direct_calls r)
         (traverse_unit Auto u
            (first_rebuild Auto u e T cannot_change preserve_direct_calls)))
      (traverse_unit Auto u e) T
    = true ->
    calls_unboxing_unit_flow3_ret_b_nr nr u (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox
      (first_bound Auto u e T cannot_change preserve_direct_calls) e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

Definition sched_bound_positions_never_ret_wk_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)) (slots : slot_kinds),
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
    renaming_ok r e = true ->
    schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_ret_b_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      u (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox
      (first_bound flag u e T cannot_change preserve_direct_calls) e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* ======================================================================== *)
(* A unit that changes a calling convention and calls a closure of code    *)
(* that it does not bind                                                    *)
(* ======================================================================== *)

Module ChangedExternalBound.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

(* Each made node from [m 7] on to the next one: the first rebuild
   deletes the last parameter of code 20, whose node is [m 7] in the
   unit, so the traversal of the first rebuilt unit makes one node fewer
   before the others. *)
Definition shift : list (node * node) :=
  map (fun k => (Node_made k, Node_made (Pos.succ k)))
    [7; 8; 9; 10; 11; 12; 13; 14; 15; 16; 17; 18; 19; 20; 21; 22; 23; 24;
     25; 26; 27; 28; 29; 30; 31; 32; 33; 34; 35].

End ChangedExternalBound.

(* ======================================================================== *)
(* A unit whose closure escapes                                             *)
(* ======================================================================== *)

Module EscapeExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

(* The call of the closure [x63] with the closure [x13], returning to the
   handler 21. *)
Definition call_63 : apply_expr :=
  {| ap_callee := Var 63; ap_call_kind := Indirect_unknown_arity;
     ap_args := [Var 13]; ap_continuation := 21; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

(* The call of [x22] with [x15] and [x16], of known arity, returning to
   the return continuation of the unit. *)
Definition call_22 : apply_expr :=
  {| ap_callee := Var 22; ap_call_kind := Indirect_known_arity None;
     ap_args := [Var 15; Var 16]; ap_continuation := 1;
     ap_exn_continuation := 2; ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value; Singleton Value];
     ap_return_arity := [Singleton Value] |}.

(* Code 20 of [CcTrailingExample] (its second parameter with no use),
   bound to [x13], which is passed to [x63]; what [x63] returns is called
   with the arguments of code 20. *)
Definition unit_expr : expr :=
  Let_static [Bind_code 20 CcTrailingExample.code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 63 Value (Closure_of_set 73 [(73, 99)] [])
          (Let 16 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Let 15 Value
                (Prim (Variadic (Make_block (Block_kind_values 0))) [])
                (Let_cont_non_recursive 21
                   (Handler [22] (make_handler_metadata [Value])
                      (Apply call_22))
                   (Apply call_63)))))).

Definition facts : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface unit_expr.

(* The tables of the compiler's schedule. *)
Definition tables : FlambdaReaperGraphSpec.tables :=
  inflate no_local facts 200 empty_tables.

Definition bound (cannot_change : list node) : list code_id :=
  first_bound Auto interface unit_expr tables cannot_change true.

(* The witnesses of known arity of the allocation [a]. *)
Definition known_witnesses (a : node) : list node :=
  flat_map
    (fun '(b, relation, w) =>
       if node_eqb b a
          && field_eqb relation (Field_call_witness Known_arity_code_pointer)
       then [w]
       else [])
    (f_constructor facts).

(* The two checks of the class, with [cannot_change]. *)
Definition old_check (cannot_change : list node) : bool :=
  calls_unboxing_unit_flow3_ret_nr (fun _ => false) interface facts tables
    cannot_change (unit_code_deps Auto interface unit_expr) [] [] unit_expr.

Definition new_check (cannot_change : list node) : bool :=
  calls_unboxing_unit_flow3_ret_b_nr (fun _ => false) interface facts tables
    cannot_change (unit_code_deps Auto interface unit_expr) [] []
    (bound cannot_change) unit_expr.

End EscapeExample.

Local Open Scope positive_scope.

Definition changed_external_bound_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ ExternalCallExample.calls ->
    let e := ChangedExternalExample.unit_expr ck in
    let F := traverse_unit Auto FlambdaReaperUnboxing.Examples.interface e in
    let T := ChangedExternalExample.tables ck in
    let cc := ChangedExternalExample.cannot_change ck in
    let B :=
      first_bound Auto FlambdaReaperUnboxing.Examples.interface e T cc true
    in
    B = [20]
    ∧ ChangedExternalExample.code20_changes ck = true
    ∧ alloc_has_code_b F B (Node_variable 63) 20 = false
    ∧ flow_reach2_b F T B true 63 20 = false
    ∧ flow_reach2_b F T B false 63 20 = false
    ∧ calls_unboxing_unit_flow3_ret_b_nr (fun _ => false)
        FlambdaReaperUnboxing.Examples.interface F T cc
        (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e)
        [] [] B e
      = true
    ∧ program_refines_observably e
        (rebuild_unit_unbox_fixed F T cc
           (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e)
           [] [] true e).

Definition escaping_code_bound_statement : Prop :=
  let F := EscapeExample.facts in
  let T := EscapeExample.tables in
  let cc := derive_cannot_change F T in
  schedule_solution (fun _ => false) F T
  ∧ EscapeExample.bound cc = [20]
  ∧ EscapeExample.bound [] = [20]
  ∧ forallb (fun w => negb (mem_node w (f_any_source F)))
      (EscapeExample.known_witnesses (Node_variable 13))
    = true
  ∧ existsb (fun w => mem_node w (f_any_source F))
      (EscapeExample.known_witnesses (Node_variable 63))
    = true
  ∧ mem_node (Node_variable 22) (t_any_source T) = true
  ∧ flow_reach2_b F T (EscapeExample.bound cc) true 22 20 = true
  ∧ EscapeExample.new_check cc = EscapeExample.old_check cc
  ∧ EscapeExample.new_check [] = false
  ∧ EscapeExample.old_check [] = false.

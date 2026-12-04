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

(* The statements of FlambdaReaperClosuresTablesFieldsSpec.v that take a
   least solution, for the tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution) in place of it.

   This file is to be reviewed: the statements, each a copy of the
   statement of FlambdaReaperClosuresTablesFieldsSpec.v named before it,
   of its name with [schedule_] before it ([schedule_] in place of
   [rebuild_] for those of the rebuild), with [schedule_solution] in
   place of [least_solution]. The proofs are
   FlambdaReaperClosuresTablesFieldsScheduleProofs.v, which needs no
   review.

   The proofs are those of FlambdaReaperClosuresTablesFieldsProofs.v: of
   the solution they read that it is closed and what [types_facts]
   holds (FlambdaReaperTypesScheduleSpec.v), which the tables of the
   schedule have, and the refinements are those of
   FlambdaReaperClosuresTablesScheduleSpec.v. Nothing is found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperUnboxing FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperLocalFields FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperClosuresTablesSpec FlambdaReaperClosuresTablesFieldsSpec
  FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperLeast.
Import ListNotations.

(* FlambdaReaperClosuresTablesFieldsSpec.
   schedule_changed_field_used_statement. *)
Definition schedule_changed_field_used_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool) (dominated : list (node * node))
    (to_unbox tcr : list node) (x : variable) (slot : function_slot)
    (decls : list (function_slot * code_id))
    (vs : list (value_slot * simple)) (r : closure_repr)
    (fu : field * unboxed_field),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    analysis_tables is_local (traverse_unit Auto u e) T cannot_change
      max_unbox_size lambda_lifting dominated to_unbox tcr
    = true ->
    (x, Closure_of_set slot decls vs) ∈ let_bindings e ->
    Keyed.lookup node_eqb (Node_variable x)
      (unit_changed_representations is_local (traverse_unit Auto u e) T
         dominated to_unbox tcr e)
    = Some r ->
    fu ∈ cr_fields r ->
    ∃ (w : value_slot) (uf : unboxed_field),
      fu = (Field_value_slot w, uf)
      ∧ existsb
          (fun n => s_field_used (solution_of_tables T) n (Field_value_slot w))
          (set_closure_nodes (traverse_unit Auto u e) (Node_variable x))
        = true.

(* FlambdaReaperClosuresTablesFieldsSpec.
   schedule_changed_field_kept_statement. *)
Definition schedule_changed_field_kept_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool) (dominated : list (node * node))
    (to_unbox tcr : list node) (x : variable) (slot : function_slot)
    (decls : list (function_slot * code_id))
    (vs : list (value_slot * simple)) (r : closure_repr) (w : value_slot)
    (uf : unboxed_field) (a : simple),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    analysis_tables is_local (traverse_unit Auto u e) T cannot_change
      max_unbox_size lambda_lifting dominated to_unbox tcr
    = true ->
    (x, Closure_of_set slot decls vs) ∈ let_bindings e ->
    Keyed.lookup node_eqb (Node_variable x)
      (unit_changed_representations is_local (traverse_unit Auto u e) T
         dominated to_unbox tcr e)
    = Some r ->
    (Field_value_slot w, uf) ∈ cr_fields r ->
    lookup w vs = Some a ->
    kept_name (solution_of_tables T) a = true.

(* FlambdaReaperClosuresTablesFieldsSpec.
   schedule_repr_unboxing_frag2_sound_statement. *)
Definition schedule_repr_unboxing_frag2_sound_statement : Prop :=
  ∀ (nr : code_id -> bool) (is_local : field -> bool) (u : unit_interface)
    (e : expr) (T : tables) (cannot_change : list node)
    (max_unbox_size : nat) (lambda_lifting : bool)
    (code_deps : finite_map code_dep) (dominated : list (node * node))
    (to_unbox tcr : list node),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    analysis_tables is_local (traverse_unit Auto u e) T cannot_change
      max_unbox_size lambda_lifting dominated to_unbox tcr
    = true ->
    repr_unboxing_frag2_nr nr is_local (traverse_unit Auto u e) T
      cannot_change code_deps dominated to_unbox tcr e
    = true ->
    repr_unboxing_frag_nr nr is_local (traverse_unit Auto u e) T cannot_change
      code_deps dominated to_unbox tcr e
    = true.

(* FlambdaReaperClosuresTablesFieldsSpec.
   schedule_repr_frag2_refines_cc_statement. *)
Definition schedule_repr_frag2_refines_cc_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    analysis_tables is_local (traverse_unit Auto u e) T cannot_change
      max_unbox_size lambda_lifting dominated to_unbox tcr
    = true ->
    repr_unboxing_frag2_nr nr is_local (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines
      (rebuild_unit_cc_from_tables (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) preserve_direct_calls e)
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit Auto u e) T
         cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr
         preserve_direct_calls e).

(* FlambdaReaperClosuresTablesFieldsSpec.
   schedule_repr_frag2_observably_statement. *)
Definition schedule_repr_frag2_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    variables_bound_once e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    check_field_used_exact is_local (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    analysis_tables is_local (traverse_unit Auto u e) T cannot_change
      max_unbox_size lambda_lifting dominated to_unbox tcr
    = true ->
    repr_unboxing_frag2_nr nr is_local (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit Auto u e) T
         cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr
         preserve_direct_calls e).

(* FlambdaReaperClosuresTablesFieldsSpec.
   schedule_repr_frag2_local_statement. *)
Definition schedule_repr_frag2_local_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool) (dominated : list (node * node))
    (to_unbox tcr : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    variables_bound_once e = true ->
    exits_one_value u e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    check_local_reads_used is_local (traverse_unit Auto u e) T = true ->
    check_field_used_exact is_local (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    analysis_tables is_local (traverse_unit Auto u e) T cannot_change
      max_unbox_size lambda_lifting dominated to_unbox tcr
    = true ->
    repr_unboxing_frag2_nr nr is_local (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_repr_fixed is_local (traverse_unit Auto u e) T
         cannot_change (unit_code_deps Auto u e) dominated to_unbox tcr
         preserve_direct_calls e).

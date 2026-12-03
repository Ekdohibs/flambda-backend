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

(* The plain class of FlambdaReaperUnboxingRefinesWithin4Spec.v with the
   check [analysis_within_reached] of
   FlambdaReaperUnboxingRefinesWithin8Spec.v and no premise on the any
   usage of the constants, which fails; a form of the check that asks the
   reader of a field a constant only by a block that it reads; and what
   is left of either check for the class with no such premise.

   This file is to be reviewed: [reached_usages_ok], [asked_read],
   [read_unused], [read_tables], [read_constants_ok], [read_poison_ok],
   [read_usages_ok], [analysis_within_read], [plain_no_constants], the
   statements and the examples. The proofs are in
   FlambdaReaperUnboxingRefinesWithin9Proofs.v and
   FlambdaReaperUnboxingRefinesWithin9PoisonProofs.v, which need no
   review.

   [asked_reached] takes a node read from a field as asked a constant
   wherever the first rebuilt unit gives a constant to a field of the same
   name, whatever the block read and the block given the constant. A unit
   of the class may then have a node of [reached_unused] whose usages are
   not those of the constants: the parameter, with no use, of tupled code,
   which the traversal reads from the field 0 of the tuple, where a block
   of the unit, unrelated to the tuple, holds a constant in its field 0.
   - [tupled_read_statement]: such a unit meets every premise of
     [plain_analysis_within_reached_first_statement] of
     FlambdaReaperUnboxingRefinesWithin8Spec.v but the any usage of the
     constants, which it does not have, and fails
     [analysis_within_reached] for every renaming that [renaming_ok]
     allows. The check fails there, not the compiler: the first rebuild
     drops only the read of the parameter of the code, and no rule on its
     facts aliases the parameter node to the constants.

   What is left of the check. [reached_usages_ok F T FF] is the part of
   [reached_constants_ok] on the usages: the constants have any usage, or
   the usages of the nodes of [reached_unused] are theirs.
   - [plain_reached_usages_statement]: for every unit of the class in its
     least tables with no local field, with every code of the unit in
     [cannot_change] and the arguments of the calls of the first rebuilt
     unit kept, with no premise on the constants, a renaming with
     [renaming_ok] under which [analysis_within_reached] is
     [reached_usages_ok]: the other conditions of the check, the fields
     given poison and the arguments given a constant among them, hold of
     every unit of the class.
   - [plain_examples_statement]: the units of
     [unrelated_parameter_statement] of
     FlambdaReaperUnboxingRefinesWithin8Spec.v, [dead_read_statement] of
     FlambdaReaperUnboxingRefinesWithin6Spec.v, [unused_parameter_statement]
     of FlambdaReaperUnboxingRefinesWithin7Spec.v,
     [unused_constants_statement] of
     FlambdaReaperUnboxingRefinesWithin5Spec.v and [tupled_read_statement]
     meet every premise of [plain_reached_usages_statement]
     ([plain_no_constants]), and none gives the constants any usage.

   [asked_read] is [asked_reached] where the reader of a field is asked a
   constant only as the rules that alias the reader of a field to the node
   of the field ask it: the block given the constant is a source of the
   base read, which has no any source, or the base read is a usage of the
   block, which has no any usage (and, for a local field, with no guard).
   [analysis_within_read] is [analysis_within_reached] with [read_unused]
   and [read_tables] in place of [reached_unused] and [reached_tables].
   - [reached_read_statement]: [analysis_within_reached] implies
     [analysis_within_read].
   - [read_closed_statement], [read_used_reach_covered_statement] and the
     six flow3 / never statements: those of
     FlambdaReaperUnboxingRefinesWithin8Spec.v with the new check.
   - [plain_analysis_within_read_first_statement]: the class passes the
     new check where [plain_analysis_within_reached_first_statement] says
     that it passes [analysis_within_reached].
   - [plain_read_usages_statement]: [plain_reached_usages_statement] with
     the new check and its part on the usages, [read_usages_ok].
   - [read_examples_statement]: the unit of [tupled_read_statement], and
     the four units above, pass the new check with no renaming.

   The arguments given poison: every plain statement asks [unit_calls_ok]
   of [args_kept] on the first rebuilt unit, that no argument is given
   poison.
   - [unused_argument_poison_statement]: in closed tables, an argument
     whose node has no use, to a call with a use, meets
     [poison_argument_ok] when given poison: the rules alias each
     parameter that the call reaches at that position to the argument.
   - [dropped_argument_example_statement]: a unit of the class whose first
     rebuild gives the argument of a call poison meets every other premise
     of [plain_reached_usages_statement], and passes both checks with no
     renaming.

   FlambdaReaperUnboxingRefinesWithin10Spec.v has a unit of the class with
   no any usage of the constants that fails [read_usages_ok], and so
   [analysis_within_read], for every renaming (a parameter of kind
   [Region], which the rebuild keeps with no use, given poison), and the
   plain statements with the arguments that the mask of the rebuild drops
   given no use in place of every argument kept. *)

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
  FlambdaReaperUnboxingRefinesWithin8Spec.
Import ListNotations.

(* ======================================================================== *)
(* A parameter of tupled code read where a block holds a constant           *)
(* ======================================================================== *)

(* Code 20 is tupled: its parameter [x30] is read from the field 0 of the
   tuple that a call of unknown arity gives it. It reads a field of [x30]
   into [x32], which nothing uses, and returns its closure. The unit binds
   the closure [x13] of the code and gives it to [Opaque_identity] (so
   that the code escapes), binds the block [x15] whose field 0 is the
   constant 7, reads that field into [x17], and returns [Is_int] of
   [x17], with the flag [Auto]. The first rebuild keeps the code and its
   parameter, and drops the read into [x32]. *)
Module TupledReadExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7
    (make_tupled_code_metadata [Singleton Value] [Singleton Value])
    (Let 32 Value
       (Prim (Unary (Block_load (Block_access_values None None Any_value)
                       Immutable 0)) [Var 30])
       (return_to 6 [Var 31])).

Definition unit_expr : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Prim (Unary (Opaque_identity Value)) [Var 13])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0)))
                [Const (Tagged_immediate 7)])
             (Let 17 Value
                (Prim (Unary (Block_load (Block_access_values None None
                                            Any_value) Immutable 0))
                   [Var 15])
                (Let 18 Value (Prim (Unary (Is_int true)) [Var 17])
                   (return_to 1 [Var 18])))))).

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

End TupledReadExample.

(* The unit meets every premise of
   [plain_analysis_within_reached_first_statement] but the any usage of
   the constants, which it does not have (the constant 7 is read into
   [x17], which only [Is_int] reads, with no any usage). The parameter
   node of code 20, to which [x30] is aliased, has no use and the usages
   of [x30] (the base of a read with no any usage); the traversal of the
   tupled code reads it from the field 0 of the tuple, and the first
   rebuilt unit gives the constant 7 to the field 0 of [x15], so that the
   node is in [reached_unused] for every renaming that keeps the facts of
   the first rebuilt unit within those of the unit; the usages of the
   constants are those of [x17] alone, and [analysis_within_reached]
   fails. *)
Definition tupled_read_statement : Prop :=
  plain_unit TupledReadExample.unit_expr = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound TupledReadExample.unit_expr)
       = true ->
       mem_node (Node_code_id id) TupledReadExample.cannot_change = true)
  ∧ plain_rebuild TupledReadExample.facts
      (solution_of_tables TupledReadExample.tables) true
      (should_preserve_of_flag Auto) TupledReadExample.unit_expr
    = true
  ∧ unit_calls_ok
      (args_kept TupledReadExample.facts
         (solution_of_tables TupledReadExample.tables))
      TupledReadExample.first
    = true
  ∧ least_solution (fun _ => false) TupledReadExample.facts
      TupledReadExample.tables
  ∧ s_any_usage (solution_of_tables TupledReadExample.tables)
      Node_all_constants
    = false
  ∧ (∀ r : list (node * node),
       renaming_ok r TupledReadExample.unit_expr = true ->
       analysis_within_reached (fun _ => false) r
         TupledReadExample.facts1 TupledReadExample.facts
         TupledReadExample.tables
       = false).

(* ======================================================================== *)
(* What is left of the check for the class                                  *)
(* ======================================================================== *)

(* The part of [reached_constants_ok] on the usages: the constants have
   any usage, or the usages of the nodes of [reached_unused] are usages of
   the constants. *)
Definition reached_usages_ok (F : facts) (T : tables) (FF : facts) : bool :=
  let P := solution_of_tables (poisoned_tables F T) in
  s_any_usage P Node_all_constants
  || forallb
       (fun '(a, u) =>
          negb (mem_node a (reached_unused F T FF))
          || s_usages P Node_all_constants u)
       (t_usages T).

(* For every unit of the class, with no premise on the constants, a
   renaming under which [analysis_within_reached] is [reached_usages_ok]:
   the fields given poison, the arguments given a constant and the other
   conditions of the check hold. *)
Definition plain_reached_usages_statement : Prop :=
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
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_reached (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = reached_usages_ok (traverse_unit flag u e) T
            (rename_facts r
               (traverse_unit flag u
                  (first_rebuild flag u e T cannot_change
                     preserve_direct_calls))).

(* The premises of [plain_reached_usages_statement], with no any usage of
   the constants. *)
Definition plain_no_constants (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (preserve_direct_calls : bool) : Prop :=
  plain_unit e = true
  ∧ (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true)
  ∧ plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true
  ∧ unit_calls_ok
      (args_kept (traverse_unit flag u e) (solution_of_tables T))
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true
  ∧ least_solution (fun _ => false) (traverse_unit flag u e) T
  ∧ s_any_usage (solution_of_tables T) Node_all_constants = false.

(* The units of [unrelated_parameter_statement], [dead_read_statement],
   [unused_parameter_statement], [unused_constants_statement] (with the
   flag [Never]) and [tupled_read_statement] meet the premises of
   [plain_reached_usages_statement], and give the constants no any
   usage. *)
Definition plain_examples_statement : Prop :=
  plain_no_constants Auto FlambdaReaperUnboxing.Examples.interface
    UnrelatedParamExample.unit_expr UnrelatedParamExample.tables
    UnrelatedParamExample.cannot_change true
  ∧ plain_no_constants Auto FlambdaReaperUnboxing.Examples.interface
      DeadReadExample.unit_expr DeadReadExample.tables
      DeadReadExample.cannot_change true
  ∧ plain_no_constants Auto FlambdaReaperUnboxing.Examples.interface
      UnusedParamExample.unit_expr UnusedParamExample.tables
      UnusedParamExample.cannot_change true
  ∧ plain_no_constants Never FlambdaReaperUnboxing.Examples.interface
      ConstantsExample.unit_expr ConstantsExample.tables
      ConstantsExample.cannot_change true
  ∧ plain_no_constants Auto FlambdaReaperUnboxing.Examples.interface
      TupledReadExample.unit_expr TupledReadExample.tables
      TupledReadExample.cannot_change true.

(* ======================================================================== *)
(* Readers asked a constant only by the blocks that they read               *)
(* ======================================================================== *)

Section Read.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
(* The facts of the first rebuilt unit, renamed. *)
Variable FF : facts.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation consts := Node_all_constants.

(* [asked_reached] of FlambdaReaperUnboxingRefinesWithin8Spec.v where a
   node read from a field is asked a constant only as the rules that alias
   the reader of a field to the node of the field ask it: [FF] gives the
   constant to that field of a block of which the base read is a usage,
   with no any usage ([alias_constructor_usage]), or which is a source of
   the base read, with no any source ([alias_accessor_source]), in the
   tables with poison; or, for a local field, of a block of which the base
   read is a usage or which is a source of it
   ([alias_local_constructor_usage], [alias_local_accessor_source]). *)
Definition asked_read (n : node) : bool :=
  existsb (fun '(a, b) => node_eqb a n && node_eqb b consts) (f_alias FF)
  || existsb
       (fun '(_, t, f) => node_eqb t n && node_eqb f consts)
       (f_propagate FF)
  || existsb
       (fun '(_, t, f) => node_eqb t n && node_eqb f consts)
       (f_alias_if_any_source FF)
  || existsb
       (fun '(t, relation, base) =>
          node_eqb t n
          && existsb
               (fun '(b, relation', f) =>
                  field_eqb relation' relation && node_eqb f consts
                  && ((s_usages S b base && negb (s_any_usage S b))
                      || (s_sources S base b && negb (s_any_source P base))
                      || (is_local relation
                          && (s_usages S b base || s_sources S base b))))
               (f_constructor FF))
       (f_accessor FF)
  || existsb
       (fun '(b, i, t) =>
          node_eqb t n
          && existsb
               (fun '(f, i', w) =>
                  node_eqb f consts && Nat.eqb i' i
                  && ((s_usages S b w && negb (s_any_usage S b))
                      || (s_sources S w b && negb (s_any_source P w))))
               (f_argument FF))
       (f_parameter FF).

(* The nodes with no use that a rule on the facts of [FF] may ask aliased
   to the constants, a parameter only by a call that reaches it, a reader
   only by a block that it reads. *)
Definition read_unused : list node :=
  filter asked_read (unused_nodes F T).

(* [reached_tables] with the nodes of [read_unused]. *)
Definition read_tables : tables :=
  let U := unused_nodes F T in
  {| t_alias := t_alias T ++ map (fun n => (n, Node_all_constants))
                               read_unused;
     t_any_usage := t_any_usage T;
     t_any_source := t_any_source T ++ U;
     t_has_usage := t_has_usage T;
     t_has_source := t_has_source T ++ U;
     t_usages := t_usages T;
     t_sources := t_sources T;
     t_reading_field := t_reading_field T;
     t_escaping_field := t_escaping_field T;
     t_field_used := t_field_used T |}.

Local Abbreviation Q := (solution_of_tables read_tables).
Local Abbreviation unused := (fun n => mem_node n (unused_nodes F T)).

(* [reached_constants_ok] with the usages asked of the constants only for
   the nodes of [read_unused]. *)
Definition read_constants_ok : bool :=
  s_any_usage P consts
  || forallb
       (fun '(a, u) =>
          negb (mem_node a read_unused) || s_usages P consts u)
       (t_usages T)
     && forallb
          (fun '(b, relation, f) =>
             negb (node_eqb f consts) || negb (s_any_usage P b)
             || is_local relation)
          (f_constructor FF)
     && forallb
          (fun '(f, _, w) =>
             negb (node_eqb f consts) || negb (s_any_source P w))
          (f_argument FF).

(* [reached_poison_ok] with [read_constants_ok] and the tables
   [read_tables]. *)
Definition read_poison_ok : bool :=
  read_constants_ok
  && forallb (fun '(c, t, f) => negb (unused c) || s_alias Q t f)
       (f_alias_if_any_source FF)
  && forallb
       (fun '(f, _, b) =>
          (negb (unused f) || s_has_usage P b)
          && (negb (unused b) || s_any_usage P f))
       (f_argument FF)
  && forallb (fun '(b, _, f) => negb (unused f) || s_has_source P b)
       (f_constructor FF)
  && forallb (fun '(_, relation, b) => negb (unused b && is_local relation))
       (f_accessor FF).

(* The part of [read_constants_ok] on the usages. *)
Definition read_usages_ok : bool :=
  s_any_usage P consts
  || forallb
       (fun '(a, u) =>
          negb (mem_node a read_unused) || s_usages P consts u)
       (t_usages T).

End Read.

(* The check with a reader asked a constant only by a block that it
   reads. *)
Definition analysis_within_read (is_local : field -> bool)
    (r : list (node * node)) (F1 F : facts) (T : tables) : bool :=
  read_poison_ok is_local F T (rename_facts r F1)
  && facts_poison_ok is_local F T (rename_facts r F1).

(* [analysis_within_reached] implies [analysis_within_read]. *)
Definition reached_read_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_reached is_local r F1 F T = true ->
    analysis_within_read is_local r F1 F T = true.

(* The statements of FlambdaReaperUnboxingRefinesWithin8Spec.v with
   [analysis_within_read] in place of [analysis_within_reached], and the
   tables [read_tables] in place of [reached_tables]. *)
Definition read_closed_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables),
    analysis_within_read is_local r F1 F T = true ->
    check_closed is_local F T = true ->
    check_local_reads_used is_local F T = true ->
    closed is_local (graph_of_facts F1)
      (solution_of_tables
         (pull_tables r (read_tables is_local F T (rename_facts r F1))))
    ∧ local_reads_used is_local (graph_of_facts F1)
        (solution_of_tables
           (pull_tables r (read_tables is_local F T (rename_facts r F1)))).

Definition read_used_reach_covered_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node)) (F1 F : facts)
    (T : tables) (e : expr),
    renaming_ok r e = true ->
    analysis_within_read is_local r F1 F T = true ->
    used_reach_covered F T F1
      (pull_tables r (read_tables is_local F T (rename_facts r F1))) e
    = true.

Definition read_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition read_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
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
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition read_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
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
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition read_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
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

Definition read_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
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
    renaming_ok r e = true ->
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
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

Definition read_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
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
    analysis_within_read is_local r
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true ->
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

(* The class passes the new check where
   [plain_analysis_within_reached_first_statement] of
   FlambdaReaperUnboxingRefinesWithin8Spec.v says that it passes
   [analysis_within_reached]. *)
Definition plain_analysis_within_read_first_statement : Prop :=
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
    s_any_usage (solution_of_tables T) Node_all_constants = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within_read (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.

(* [plain_reached_usages_statement] with the new check: for every unit of
   the class, with no premise on the constants, a renaming under which
   [analysis_within_read] is [read_usages_ok]. *)
Definition plain_read_usages_statement : Prop :=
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

(* The unit of [tupled_read_statement], which fails
   [analysis_within_reached] for every renaming, passes
   [analysis_within_read] with no renaming: the base that the parameter of
   code 20 is read from, the tuple, has neither [x15] as a source nor a
   usage of [x15]. The units of [unrelated_parameter_statement],
   [dead_read_statement], [unused_parameter_statement] and
   [unused_constants_statement] pass it with no renaming. *)
Definition read_examples_statement : Prop :=
  analysis_within_read (fun _ => false) [] TupledReadExample.facts1
    TupledReadExample.facts TupledReadExample.tables
  = true
  ∧ analysis_within_read (fun _ => false) []
      UnrelatedParamExample.facts1 UnrelatedParamExample.facts
      UnrelatedParamExample.tables
    = true
  ∧ analysis_within_read (fun _ => false) [] DeadReadExample.facts1
      DeadReadExample.facts DeadReadExample.tables
    = true
  ∧ analysis_within_read (fun _ => false) [] UnusedParamExample.facts1
      UnusedParamExample.facts UnusedParamExample.tables
    = true
  ∧ analysis_within_read (fun _ => false) [] ConstantsExample.facts1
      ConstantsExample.facts ConstantsExample.tables
    = true.

(* ======================================================================== *)
(* An argument given poison                                                 *)
(* ======================================================================== *)

(* Code 20 returns its closure, and its parameter [x30] has no use. The
   unit binds the closure [x13] of the code and the empty block [x15],
   calls [x13] directly with [x15] and returns the result, with the flag
   [Auto]. The first rebuild drops [x15] and gives the argument poison,
   the parameter of the code having no use. *)
Module DroppedArgExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7 (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 6 [Var 31]).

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

End DroppedArgExample.

(* The unit meets every premise of [plain_reached_usages_statement] and
   [plain_read_usages_statement] but [unit_calls_ok] of [args_kept] on the
   first rebuilt unit, which every plain statement asks: the first
   rebuild gives the argument of the call poison. It gives the constants
   no any usage, and passes [analysis_within_reached] and
   [analysis_within_read] with no renaming: the argument given poison
   meets [poison_argument_ok]. *)
Definition dropped_argument_example_statement : Prop :=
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
      (args_kept DroppedArgExample.facts
         (solution_of_tables DroppedArgExample.tables))
      DroppedArgExample.first
    = false
  ∧ least_solution (fun _ => false) DroppedArgExample.facts
      DroppedArgExample.tables
  ∧ s_any_usage (solution_of_tables DroppedArgExample.tables)
      Node_all_constants
    = false
  ∧ analysis_within_reached (fun _ => false) [] DroppedArgExample.facts1
      DroppedArgExample.facts DroppedArgExample.tables
    = true
  ∧ analysis_within_read (fun _ => false) [] DroppedArgExample.facts1
      DroppedArgExample.facts DroppedArgExample.tables
    = true.

(* An argument given poison whose node has no use, to a call with a use,
   meets [poison_argument_ok] in closed tables: the two rules that alias a
   parameter to an argument alias every parameter that the call reaches
   at that position to the argument, so that the parameter has no use
   either. *)
Definition unused_argument_poison_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables) (s : node) (i : nat)
    (w : node),
    check_closed is_local F T = true ->
    In (s, i, w) (f_argument F) ->
    s_has_usage (solution_of_tables T) s = false ->
    s_has_usage (solution_of_tables T) w = true ->
    poison_argument_ok F T Node_all_constants i w = true.

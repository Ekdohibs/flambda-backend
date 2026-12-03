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

(* The proofs of the statements of
   FlambdaReaperUnboxingRefinesWithin13CcSpec.v: by computation, and for
   every renaming in [cc_leading_param_example_statement] by
   [no_renaming_within], on abstract facts, whose premises are computed.
   Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaModel FlambdaMapSpec
  FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperSolution FlambdaReaperSolutionProofs
  FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation check_least_sound := check_least_sound (only parsing).
End LP.
Module WP.
  Import FlambdaReaperUnboxingRefinesWithinProofs.
  Abbreviation list_within_In := list_within_In (only parsing).
End WP.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation inb_In := inb_In (only parsing).
End W3P.

Local Abbreviation known := (Field_call_witness Known_arity_code_pointer).

(* A variable of the term is not renamed. *)
Lemma renamed_variable_of (r : list (node * node)) (e : expr)
    (x : variable) :
  renaming_ok r e = true -> among x (variables_of e) = true ->
  renamed r (Node_variable x) = Node_variable x.
Proof.
  intros Hr Hx. unfold renamed.
  destruct (find (fun p => node_eqb (fst p) (Node_variable x)) r)
    as [[a b] | ] eqn:E; [ | reflexivity ].
  apply find_some in E as [Hin Ha]. cbn [fst] in Ha.
  apply node_eqb_eq in Ha. subst a.
  unfold renaming_ok in Hr. rewrite forallb_forall in Hr.
  specialize (Hr _ Hin). cbv beta iota in Hr. rewrite Hx in Hr.
  discriminate.
Qed.

(* The argument of [cc_leading_param_example_statement], on abstract
   facts: where the unit reads the witness of known arity off [x13] into
   [m8] alone, whose parameter at position 0 is [m6] alone, and the
   first rebuilt unit reads [m7] off [x13], with the parameter [m6] at
   position 0, to which it aliases [x32], no renaming that keeps [x13] and
   [x32] takes its facts within the unit's, unless the unit's tables alias
   [x32] to [m6]. *)
Lemma no_renaming_within (F F1 : facts) (T : tables)
    (r : list (node * node)) (x13 x32 m6 m7 m8 : node) :
  renamed r x13 = x13 -> renamed r x32 = x32 ->
  In (x13, known, m7) (f_constructor F1) ->
  In (m7, 0, m6) (f_parameter F1) ->
  In (x32, m6) (f_alias F1) ->
  forallb
    (fun '(b, f, k) =>
       negb (node_eqb b x13 && field_eqb f known) || node_eqb k m8)
    (f_constructor F) = true ->
  forallb
    (fun '(b, i, t) => negb (node_eqb b m8 && Nat.eqb i 0) || node_eqb t m6)
    (f_parameter F) = true ->
  mem_pair x32 m6 (f_alias F) = false ->
  s_alias (solution_of_tables (poisoned_tables F T)) x32 m6 = false ->
  facts_poison_ok (fun _ => false) F T (rename_facts r F1) = false.
Proof.
  intros R13 R32 C1 P1 A1 CF PF AF AP.
  destruct (facts_poison_ok (fun _ => false) F T (rename_facts r F1))
    eqn:E; [ exfalso | reflexivity ].
  unfold facts_poison_ok in E.
  apply andb_true_iff in E as [E _]. apply andb_true_iff in E as [E _].
  apply andb_true_iff in E as [E _]. apply andb_true_iff in E as [E _].
  apply andb_true_iff in E as [E _]. apply andb_true_iff in E as [E _].
  apply andb_true_iff in E as [E Hpa]. apply andb_true_iff in E as [E _].
  apply andb_true_iff in E as [E Hco]. apply andb_true_iff in E as [E _].
  apply andb_true_iff in E as [Hal _].
  (* The read of the witness off the closure fixes its image. *)
  assert (Hm7 : renamed r m7 = m8).
  { rewrite forallb_forall in Hco.
    assert (Hin : In (renamed r x13, known, renamed r m7)
                    (f_constructor (rename_facts r F1))).
    { cbn [rename_facts f_constructor]. apply in_map_iff.
      exists (x13, known, m7). split; [ reflexivity | exact C1 ]. }
    specialize (Hco _ Hin). cbv beta iota in Hco.
    unfold poison_constructor_ok in Hco. cbn [is_real_field] in Hco.
    rewrite andb_false_r in Hco. cbn [andb orb] in Hco.
    rewrite orb_false_r in Hco.
    apply (W3P.inb_In node_field_node_eq_dec) in Hco. rewrite R13 in Hco.
    rewrite forallb_forall in CF. specialize (CF _ Hco). cbv beta iota in CF.
    rewrite node_eqb_refl, field_eqb_refl in CF. cbn [andb negb orb] in CF.
    apply node_eqb_eq in CF. exact CF. }
  (* The parameter at position 0 of that witness fixes the image of the
     parameter node. *)
  assert (Hm6 : renamed r m6 = m6).
  { assert (Hin1 : In (renamed r m7, 0, renamed r m6)
                     (f_parameter (rename_facts r F1))).
    { cbn [rename_facts f_parameter]. apply in_map_iff.
      exists (m7, 0, m6). split; [ reflexivity | exact P1 ]. }
    pose proof (WP.list_within_In _ _ _ Hpa _ Hin1) as Hin.
    rewrite Hm7 in Hin.
    rewrite forallb_forall in PF. specialize (PF _ Hin). cbv beta iota in PF.
    rewrite node_eqb_refl in PF. cbn [Nat.eqb andb negb orb] in PF.
    apply node_eqb_eq in PF. exact PF. }
  (* The alias of the kept parameter to it is not in the unit's tables. *)
  rewrite forallb_forall in Hal.
  assert (Hin : In (renamed r x32, renamed r m6)
                  (f_alias (rename_facts r F1))).
  { cbn [rename_facts f_alias]. apply in_map_iff.
    exists (x32, m6). split; [ reflexivity | exact A1 ]. }
  specialize (Hal _ Hin). cbv beta iota in Hal. rewrite R32, Hm6 in Hal.
  rewrite AF, AP in Hal. discriminate Hal.
Qed.

Lemma cc_leading_facts (r : list (node * node)) :
  renaming_ok r CcLeadingExample.unit_expr = true ->
  facts_poison_ok (fun _ => false) CcLeadingExample.facts
    CcLeadingExample.tables (rename_facts r CcLeadingExample.facts1)
  = false.
Proof.
  intros Hr.
  apply (no_renaming_within CcLeadingExample.facts CcLeadingExample.facts1
           CcLeadingExample.tables r (Node_variable 13%positive)
           (Node_variable 32%positive) (Node_made 6%positive)
           (Node_made 7%positive) (Node_made 8%positive)).
  - apply (renamed_variable_of r CcLeadingExample.unit_expr); [ exact Hr | ].
    vm_compute. reflexivity.
  - apply (renamed_variable_of r CcLeadingExample.unit_expr); [ exact Hr | ].
    vm_compute. reflexivity.
  - apply (W3P.inb_In node_field_node_eq_dec). vm_compute. reflexivity.
  - apply (W3P.inb_In node_nat_node_eq_dec). vm_compute. reflexivity.
  - apply (W3P.inb_In node_pair_eq_dec). vm_compute. reflexivity.
  - vm_compute. reflexivity.
  - vm_compute. reflexivity.
  - vm_compute. reflexivity.
  - vm_compute. reflexivity.
Qed.

Theorem cc_leading_param_example : cc_leading_param_example_statement.
Proof.
  unfold cc_leading_param_example_statement.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  intros r Hr. pose proof (cc_leading_facts r Hr) as E.
  unfold analysis_within, analysis_within_read.
  rewrite E, !andb_false_r. split; reflexivity.
Qed.

Theorem cc_trailing_param_example : cc_trailing_param_example_statement.
Proof.
  unfold cc_trailing_param_example_statement.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity | ].
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.

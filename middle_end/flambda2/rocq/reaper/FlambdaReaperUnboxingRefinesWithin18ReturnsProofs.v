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

(* [plain_returns_unused_statement] of
   FlambdaReaperUnboxingRefinesWithin11Spec.v for the tables of the
   compiler's schedule. Nothing here needs review.

   The proof of FlambdaReaperUnboxingRefinesWithin11Proofs.v reads of
   least tables that they are closed and that each tuple is derived by the
   rules ([dead_claim_holds], [unread_no_usages], [ret_claim_holds], by
   induction or case on the derivations). None of the three reads a guard
   of a rule: each looks at which rule concluded a usage, a source or an
   alias, and at the tuples it read. In the tables of the schedule each
   tuple is concluded at a stage by a rule from tuples of the stage, which
   the tables keep (FlambdaReaperScheduleProofs.reached_support), so the
   same cases go through by an induction on the stages
   (FlambdaReaperScheduleProofs.stage_ind), the tuples read by a rule
   being in the tables. [plain_reads] of
   FlambdaReaperUnboxingRefinesWithin11ReadsProofs.v reads only that the
   tables are closed; its proof is copied with the tables of the schedule
   ([sched_plain_reads]). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaWellKindedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs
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
  FlambdaReaperUnboxingRefinesWithin11Spec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin10Proofs
  FlambdaReaperUnboxingRefinesWithin11IsolatedProofs
  FlambdaReaperUnboxingRefinesWithin11ReadsProofs
  FlambdaReaperScheduleProofs.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin11ReadsProofs.
Import ListNotations.

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* Splits a conjunction of tests. *)
Ltac split_tests H :=
  repeat match type of H with
  | (_ && _) = true =>
    let H' := fresh H in apply andb_true_iff in H as [H H']
  end.

(* A test [forallb] read at a member. *)
Lemma forallb_at {A : Type} (p : A -> bool) (l : list A) (x : A) :
  forallb p l = true -> x ∈ l -> p x = true.
Proof. intros H Hx. rewrite forallb_forall in H. exact (H x Hx). Qed.

(* ======================================================================== *)
(* The reads of the returns                                                 *)
(* ======================================================================== *)

(* [plain_reads] of FlambdaReaperUnboxingRefinesWithin11ReadsProofs.v for
   the tables of the schedule: its proof reads only that they are
   closed. *)
Theorem sched_plain_reads (flag : reaper_preserve_direct_calls)
    (u : unit_interface)
    (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  valued_unit e = true ->
  ∃ Dn : node -> Prop,
    (∀ w, Dn w ->
       (∀ fr, (w, fr) ∈ f_alias (traverse_unit flag u e) -> False)
       ∧ (∀ c fr, (c, w, fr) ∈ f_propagate (traverse_unit flag u e) ->
            s_has_usage (solution_of_tables T) c = false)
       ∧ (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source (traverse_unit flag u e)
            -> False)
       ∧ (∀ i t, (w, i, t) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ b i, (b, i, w) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ f fr, (w, f, fr) ∈ f_constructor (traverse_unit flag u e) -> False)
       ∧ (∀ f b, (w, f, b) ∈ f_accessor (traverse_unit flag u e) -> Dn b))
    ∧ (∀ to_ f w, (to_, f, w) ∈ f_accessor (traverse_unit flag u e) ->
         is_return_field f = true ->
         s_has_usage (solution_of_tables T) to_ = true
         ∨ is_return_node (traverse_unit flag u e) to_ = true
         ∨ unread (traverse_unit flag u e) to_ = true ∨ Dn w).
Proof.
  intros Hpu Hpr Hleast Hvu.
  set (S := solution_of_tables T).
  destruct (unit_reads S (Node_made 1) flag u e pdc eq_refl Hpu Hpr Hvu)
    as (Cn & Un & G & Htop).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound _ _ _
                (proj2 Hleast)) as Hcl.
  rewrite FlambdaReaperCallingConventions.traverse_unit_acc_facts in Hcl |- *.
  set (A := FlambdaReaperCallingConventions.traverse_unit_acc flag u e)
    in *.
  destruct G as (G1 & _).
  assert (Gc : ∀ g, g ∈ acc_facts A -> goodC Cn Un g)
    by (intros g Hg; exact (proj1 (G1 g Hg))).
  set (Fl := facts_of_list (acc_facts A)) in *.
  assert (Hany : ∀ x, Fact_any_usage x ∈ acc_facts A ->
            s_has_usage S x = true).
  { intros x Hx. apply (has_usage_any _ _ _ Hcl).
    apply (any_usage_input _ _ _ Hcl). cbn [graph_of_facts g_any_usage].
    exact (to_fol _ _ _ (fun fct => match fct with
                                     | Fact_any_usage x => [x]
                                     | _ => []
                                     end) x Hx (or_introl eq_refl)). }
  exists (fun w => ∃ id, s_has_usage S (Node_code_id id) = false ∧ Cn w id).
  split.
  - intros w (id & Hid & Hw).
    split; [ | split; [ | split; [ | split; [ | split; [ | split ] ] ] ] ].
    + intros fr Hin. apply fol_alias in Hin. apply (proj1 (Gc _ Hin)).
      exists id. exact Hw.
    + intros c fr Hin. apply fol_propagate in Hin.
      rewrite (proj1 (Gc _ Hin) id Hw). exact Hid.
    + intros c fr Hin. apply fol_if_any_source in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros i t Hin. apply fol_parameter in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros b i Hin. apply fol_parameter in Hin.
      apply (proj2 (Gc _ Hin)). exists id. exact Hw.
    + intros f fr Hin. apply fol_constructor in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros f b Hin. apply fol_accessor in Hin.
      exists id. split; [ exact Hid | exact (proj1 (Gc _ Hin) id Hw) ].
  - intros to_ f w Hin Hf. apply fol_accessor in Hin.
    destruct (G1 _ Hin) as (_ & Ra & _).
    destruct f; try discriminate Hf. cbn [RA] in Ra.
    destruct Ra as [H | [H | [H | [(b & k & H) | [H | [(id & H1 & H2)
                   | (c & nw & H1 & H2 & H3)]]]]]].
    + left. exact H.
    + left. subst to_. exact (Hany _ Htop).
    + left. exact (Hany _ H).
    + right; left. unfold is_return_node. apply existsb_exists.
      exists (b, Field_return_of_call k, to_). split.
      * exact (to_fol _ _ _ (fun fct => match fct with
                                        | Fact_constructor b f x => [(b, f, x)]
                                        | _ => []
                                        end) _ H (or_introl eq_refl)).
      * cbn. apply node_eqb_refl.
    + right; right; left. exact (unread_of_good S (Node_made 1) Cn Un _ to_ Gc
      H).
    + destruct (s_has_usage S (Node_code_id id)) eqn:Eh.
      * left. apply (has_usage_any _ _ _ Hcl).
        apply (any_usage_use _ _ _ Hcl (Node_code_id id) to_ Eh).
        cbn [graph_of_facts g_use].
        exact (to_fol _ _ _ (fun fct => match fct with
                                         | Fact_use x y => [(x, y)]
                                         | _ => []
                                         end) _ H1 (or_introl eq_refl)).
      * right; right; right. exists id. split; [ exact Eh | exact H2 ].
    + left.
      pose proof (Hany c H1) as Hc.
      assert (Hn : s_has_usage S nw = true).
      { apply (has_usage_accessor _ _ _ Hcl c Field_code_id_of_call_witness
                 nw Hc).
        cbn [graph_of_facts g_accessor].
        exact (to_fol _ _ _ (fun fct => match fct with
                                         | Fact_accessor x f y => [(x, f, y)]
                                         | _ => []
                                         end) _ H2 (or_introl eq_refl)). }
      apply (has_usage_accessor _ _ _ Hcl nw
               (Field_call_witness Unknown_arity_code_pointer) to_ Hn).
      cbn [graph_of_facts g_accessor].
      exact (to_fol _ _ _ (fun fct => match fct with
                                       | Fact_accessor x f y => [(x, f, y)]
                                       | _ => []
                                       end) _ H3 (or_introl eq_refl)).
Qed.
(* ======================================================================== *)
(* The returns of the witnesses, in the tables of the schedule              *)
(* ======================================================================== *)

Section Graph.

Variable F : facts.
Variable T : tables.
Hypothesis Hsched : schedule_solution (fun _ => false) F T.

Local Abbreviation G := (graph_of_facts F).
Local Abbreviation Sol := (solution_of_tables T).

Lemma sched_closed : closed (fun _ => false) G Sol.
Proof.
  exact (FlambdaReaperSolutionProofs.check_closed_sound _ F T
           (proj2 Hsched)).
Qed.

(* No rule concludes an escaping field: there is no local field. *)
Lemma sched_no_escaping (r : field) (x : node) :
  holds Sol (Atom_escaping_field r x) = true -> False.
Proof.
  intros H.
  refine (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
            (fun a => match a with
                      | Atom_escaping_field _ _ => False
                      | _ => True
                      end) _ (proj1 Hsched) (Atom_escaping_field r x) H).
  intros f s U a _ _ _ Hc.
  destruct Hc; cbn beta iota; trivial; discriminate.
Qed.

(* Nor at a stage within the tables. *)
Lemma sched_no_escaping_in (V : tables) :
  (∀ b : atom,
     holds (solution_of_tables V) b = true -> holds Sol b = true) ->
  ∀ (r : field) (x : node),
    s_escaping_field (solution_of_tables V) r x = true -> False.
Proof.
  intros Hincl r x H.
  exact (sched_no_escaping r x (Hincl (Atom_escaping_field r x) H)).
Qed.

(* Each tuple of the tables is concluded at a stage within them. *)
Lemma sched_support (a : atom) :
  holds Sol a = true ->
  ∃ (first second : bool) (V : tables),
    (∀ b : atom,
       holds (solution_of_tables V) b = true -> holds Sol b = true)
    ∧ concludes (fun _ => false) G first second (solution_of_tables V) a.
Proof.
  intros H.
  destruct (FlambdaReaperScheduleProofs.reached_support _ F T
              (proj1 Hsched) a H) as (f & s & V & _ & Hincl & Hc).
  exists f, s, V. split; [ exact Hincl | exact Hc ].
Qed.

(* A node that nothing reaches. *)
Inductive dead (w : node) : Prop :=
  | dead_intro :
      (∀ fr, (w, fr) ∈ f_alias F -> False) ->
      (∀ c fr, (c, w, fr) ∈ f_propagate F -> s_has_usage Sol c = false) ->
      (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source F -> False) ->
      (∀ i t, (w, i, t) ∈ f_parameter F -> False) ->
      (∀ b i, (b, i, w) ∈ f_parameter F -> False) ->
      (∀ f fr, (w, f, fr) ∈ f_constructor F -> False) ->
      (∀ f b, (w, f, b) ∈ f_accessor F -> dead b) ->
      dead w.

Lemma dead_read_dead (fuel : nat) :
  ∀ w, dead_read fuel F Sol w = true -> dead w.
Proof.
  induction fuel as [ | fuel IH]; intros w H; [ discriminate H | ].
  cbn [dead_read] in H. split_tests H.
  constructor.
  - intros fr Hin. pose proof (forallb_at _ _ _ H Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E.
  - intros c fr Hin. pose proof (forallb_at _ _ _ H4 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. apply negb_true_iff in E.
    exact E.
  - intros c fr Hin. pose proof (forallb_at _ _ _ H3 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E.
  - intros i t Hin. pose proof (forallb_at _ _ _ H2 Hin) as E. cbn in E.
    rewrite node_eqb_refl, orb_true_r in E. cbn in E. discriminate E.
  - intros b i Hin. pose proof (forallb_at _ _ _ H2 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E.
  - intros f fr Hin. pose proof (forallb_at _ _ _ H1 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E.
  - intros f b Hin. pose proof (forallb_at _ _ _ H0 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. exact (IH b E).
Qed.

(* A set of nodes that nothing reaches. *)
Definition dead_set (Dn : node -> Prop) : Prop :=
  ∀ w, Dn w ->
    (∀ fr, (w, fr) ∈ f_alias F -> False)
    ∧ (∀ c fr, (c, w, fr) ∈ f_propagate F -> s_has_usage Sol c = false)
    ∧ (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source F -> False)
    ∧ (∀ i t, (w, i, t) ∈ f_parameter F -> False)
    ∧ (∀ b i, (b, i, w) ∈ f_parameter F -> False)
    ∧ (∀ f fr, (w, f, fr) ∈ f_constructor F -> False)
    ∧ (∀ f b, (w, f, b) ∈ f_accessor F -> Dn b).

Lemma dead_set_dead : dead_set dead.
Proof.
  intros w Hw. destruct Hw as [h1 h2 h3 h4 h5 h6 h7].
  exact (conj h1 (conj h2 (conj h3 (conj h4 (conj h5 (conj h6 h7)))))).
Qed.


Section Dead.

Variable Dn : node -> Prop.
Hypothesis HDn : dead_set Dn.

Definition dead_claim (a : atom) : Prop :=
  match a with
  | Atom_alias to_ _ => Dn to_ -> False
  | Atom_sources x _ => Dn x -> False
  | Atom_usages b x => Dn x -> b = x
  | _ => True
  end.

Lemma dead_claim_holds (a : atom) : holds Sol a = true -> dead_claim a.
Proof.
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           dead_claim); [ | exact (proj1 Hsched) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn; cbn [dead_claim] in *; try exact I;
    intros Hx; try reflexivity;
    pose proof (HDn _ Hx) as (h1 & h2 & h3 & h4 & h5 & h6 & h7); unfold_rels.
  - (* alias_input *) eauto.
  - (* alias_propagate *)
    pose proof (Hincl (Atom_any_usage if_used) H0) as Hh. cbn in Hh.
    pose proof (has_usage_any _ _ _ sched_closed _ Hh) as Hu.
    pose proof (h2 _ _ H1) as Hn. cbn in Hu, Hn. congruence.
  - (* alias_if_any_source *) eauto.
  - (* alias_constructor_usage *)
    pose proof (h7 _ _ H3) as Hdb.
    pose proof (IH (Atom_usages base base_use) H1 Hdb) as Eb. subst base.
    exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 (HDn _ Hdb))))))
             _ _ H0).
  - (* alias_local_constructor_usage *) discriminate.
  - (* alias_parameter_usage *) eauto.
  - (* alias_accessor_source *)
    exact (IH (Atom_sources base base_source) H1 (h7 _ _ H0)).
  - (* alias_local_accessor_source *) discriminate.
  - (* alias_escaping_reading *)
    exact (sched_no_escaping _ _ (Hincl (Atom_escaping_field relation from)
                                    H0)).
  - (* alias_argument_source *) eauto.
  - (* usages_alias *)
    pose proof (IH (Atom_usages to_ usage) H0 Hx) as E. subst to_.
    exfalso. exact (IH (Atom_alias usage from) H2 Hx).
  - (* sources_constructor *) eauto.
  - (* sources_parameter *) eauto.
  - (* sources_alias *) exact (IH (Atom_alias to_ from) H2 Hx).
Qed.

Lemma dead_no_usages (b x : node) :
  Dn x -> holds Sol (Atom_usages b x) = true -> b = x.
Proof. intros Hx Hd. exact (dead_claim_holds _ Hd Hx). Qed.

Lemma dead_no_sources (x s : node) :
  Dn x -> holds Sol (Atom_sources x s) = true -> False.
Proof. intros Hx Hd. exact (dead_claim_holds _ Hd Hx). Qed.

Lemma dead_no_constructor (w : node) (f : field) (fr : node) :
  Dn w -> (w, f, fr) ∈ f_constructor F -> False.
Proof.
  intros Hw Hc.
  exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 (HDn _ Hw)))))) _ _ Hc).
Qed.

End Dead.

Lemma unread_no_usages (x u : node) :
  unread F x = true -> holds Sol (Atom_usages x u) = true -> False.
Proof.
  intros Hu Hd. unfold unread in Hu. split_tests Hu.
  assert (Ha : ∀ t f, (t, f, x) ∈ f_accessor F -> False).
  { intros t f Hin. pose proof (forallb_at _ _ _ Hu Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hg1 : ∀ i b, (x, i, b) ∈ f_argument F -> False).
  { intros i b Hin. pose proof (forallb_at _ _ _ Hu4 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hg2 : ∀ fr i, (fr, i, x) ∈ f_argument F -> False).
  { intros fr i Hin. pose proof (forallb_at _ _ _ Hu4 Hin) as E. cbn in E.
    rewrite node_eqb_refl, orb_true_r in E. cbn in E. discriminate E. }
  assert (Hal : ∀ t, (t, x) ∈ f_alias F -> False).
  { intros t Hin. pose proof (forallb_at _ _ _ Hu3 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hp : ∀ c t, (c, t, x) ∈ f_propagate F -> False).
  { intros c t Hin. pose proof (forallb_at _ _ _ Hu2 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hi : ∀ c t, (c, t, x) ∈ f_alias_if_any_source F -> False).
  { intros c t Hin. pose proof (forallb_at _ _ _ Hu1 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  assert (Hc : ∀ b f, (b, f, x) ∈ f_constructor F -> False).
  { intros b f Hin. pose proof (forallb_at _ _ _ Hu0 Hin) as E. cbn in E.
    rewrite node_eqb_refl in E. cbn in E. discriminate E. }
  destruct (sched_support _ Hd) as (f0 & s0 & V & Hincl & Hcn).
  inversion Hcn; subst; [ unfold_rels; eauto | unfold_rels; eauto | ].
  match goal with
  | H : s_alias _ ?t x = true |- _ =>
    destruct (sched_support (Atom_alias t x) (Hincl (Atom_alias t x) H))
      as (f1 & s1 & V1 & Hincl1 & Hcn1)
  end.
  inversion Hcn1; subst;
    try (exfalso; eapply (sched_no_escaping_in V1 Hincl1); eassumption);
    unfold_rels; try discriminate; eauto.
Qed.


Section Returns.

Variable Dn : node -> Prop.
Hypothesis HDn : dead_set Dn.
Hypothesis Hiso : returns_isolated F = true.
Hypothesis Hrr :
  ∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
    s_has_usage Sol to_ = true ∨ is_return_node F to_ = true
    ∨ unread F to_ = true ∨ Dn w.

Lemma iso_parts :
  (∀ t f b, (t, f, b) ∈ f_accessor F -> is_return_node F b = false)
  ∧ (∀ fr i b, (fr, i, b) ∈ f_argument F -> is_return_node F fr = false)
  ∧ (∀ fr i b, (fr, i, b) ∈ f_argument F -> is_return_node F b = false)
  ∧ (∀ t fr, (t, fr) ∈ f_alias F -> is_return_node F fr = false)
  ∧ (∀ c t fr, (c, t, fr) ∈ f_propagate F -> is_return_node F fr = false)
  ∧ (∀ c t fr, (c, t, fr) ∈ f_alias_if_any_source F ->
       is_return_node F fr = false)
  ∧ (∀ b f fr, (b, f, fr) ∈ f_constructor F -> is_return_field f = false ->
       is_return_node F fr = false).
Proof.
  pose proof Hiso as H. unfold returns_isolated in H. split_tests H.
  repeat split.
  - intros t f b Hin. pose proof (forallb_at _ _ _ H Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros fr i b Hin. pose proof (forallb_at _ _ _ H4 Hin) as E. cbn in E.
    apply negb_true_iff, orb_false_iff in E. exact (proj1 E).
  - intros fr i b Hin. pose proof (forallb_at _ _ _ H4 Hin) as E. cbn in E.
    apply negb_true_iff, orb_false_iff in E. exact (proj2 E).
  - intros t fr Hin. pose proof (forallb_at _ _ _ H3 Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros c t fr Hin. pose proof (forallb_at _ _ _ H2 Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros c t fr Hin. pose proof (forallb_at _ _ _ H1 Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros b f fr Hin Hf. pose proof (forallb_at _ _ _ H0 Hin) as E. cbn in E.
    rewrite Hf in E. apply negb_true_iff in E. exact E.
Qed.

Definition ret_claim (a : atom) : Prop :=
  match a with
  | Atom_usages n _ =>
    is_return_node F n = true -> s_has_usage Sol n = false -> False
  | _ => True
  end.

Lemma ret_claim_holds (a : atom) : holds Sol a = true -> ret_claim a.
Proof.
  destruct iso_parts as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           ret_claim); [ | exact (proj1 Hsched) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn; cbn [ret_claim] in *; try exact I; intros Hr Hn.
  - (* usages_accessor *)
    unfold_rels. rewrite (Ia _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_argument *)
    unfold_rels. rewrite (Ig2 _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_alias *)
    pose proof (IH (Atom_usages to_ usage) H0) as IH0. cbn [ret_claim] in IH0.
    pose proof (Hincl (Atom_usages to_ usage) H0) as Hut.
    pose proof (Hincl (Atom_alias to_ from) H2) as Hal. cbn [holds] in Hal.
    assert (Hnt : s_has_usage Sol to_ = false).
    { destruct (s_has_usage Sol to_) eqn:Et; [ | reflexivity ].
      pose proof (has_usage_alias _ _ _ sched_closed _ _ Et Hal) as Hf.
      cbn in Hf. cbn in Hn. congruence. }
    destruct (FlambdaReaperScheduleProofs.reached_support _ F U HU
                (Atom_alias to_ from) H2) as (f1 & s1 & V & _ & HVU & Hc1).
    assert (HVT : ∀ b : atom,
               holds (solution_of_tables V) b = true -> holds Sol b = true)
      by (intros b Hb; exact (Hincl b (HVU b Hb))).
    clear H H0 H1 H2 H3.
    inversion Hc1; subst;
      try (exfalso; eapply (sched_no_escaping_in V HVT); eassumption);
      unfold_rels.
    + match goal with
      | H : (_, _) ∈ f_alias F |- _ => rewrite (Ial _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_propagate F |- _ => rewrite (Ip _ _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_alias_if_any_source F |- _ =>
        rewrite (Ii _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_constructor_usage *)
      match goal with
      | Hc0 : (?b, ?rel, _) ∈ f_constructor F,
        Hu0 : mem_pair ?b ?bu (t_usages V) = true,
        Ha0 : (_, ?rel, ?bu) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_usages b bu) Hu0) as Hbu;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | E]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (unread_no_usages _ _ E Hut)
        | pose proof (dead_no_usages Dn HDn _ _ E Hbu) as Eb;
          rewrite <- Eb in E;
          exact (dead_no_constructor Dn HDn _ _ _ E Hc0) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_accessor_source *)
      match goal with
      | Hc0 : (?bs, ?rel, _) ∈ f_constructor F,
        Hs0 : mem_pair ?b ?bs (t_sources V) = true,
        Ha0 : (_, ?rel, ?b) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_sources b bs) Hs0) as Hbs;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | E]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (unread_no_usages _ _ E Hut)
        | exact (dead_no_sources Dn HDn _ _ E Hbs) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
Qed.

End Returns.

Lemma rr_parts (Hrr : return_reads_ok F T = true)
    (to_ : node) (f : field) (w : node) :
  (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
  s_has_usage Sol to_ = true ∨ is_return_node F to_ = true
  ∨ unread F to_ = true ∨ dead w.
Proof.
  intros Hin Hf. pose proof (forallb_at _ _ _ Hrr Hin) as E.
  cbv beta iota zeta in E. rewrite Hf in E. cbv iota in E.
  apply orb_true_iff in E as [E | E].
  - apply orb_true_iff in E as [E | E].
    + apply orb_true_iff in E as [E | E]; [ left; exact E | ].
      right; left; exact E.
    + right; right; left; exact E.
  - right; right; right. exact (dead_read_dead _ _ E).
Qed.

End Graph.

(* The class of the statements, with a set of nodes that nothing reaches in
   place of [return_reads_ok]. *)
Lemma sched_returns_unused_of_set (F : facts) (T : tables)
    (Dn : node -> Prop) :
  schedule_solution (fun _ => false) F T ->
  returns_isolated F = true ->
  dead_set F T Dn ->
  (∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
     s_has_usage (solution_of_tables T) to_ = true
     ∨ is_return_node F to_ = true ∨ unread F to_ = true ∨ Dn w) ->
  returns_unused_ok F T = true.
Proof.
  intros Hsched Hiso HDn Hrr. unfold returns_unused_ok.
  apply forallb_forall. intros [[b relation] n] Hin. cbv beta iota.
  destruct relation; try reflexivity.
  destruct (s_has_usage (solution_of_tables T) n) eqn:En; [ reflexivity | ].
  cbn [orb]. apply forallb_forall. intros [x y] Hxy. cbv beta iota.
  destruct (node_eqb x n) eqn:Ex; [ | reflexivity ]. exfalso.
  apply node_eqb_eq in Ex. subst x.
  assert (Hu : holds (solution_of_tables T) (Atom_usages n y) = true).
  { change (mem_pair n y (t_usages T) = true). apply mem_pair_In.
    exact Hxy. }
  apply (ret_claim_holds F T Hsched Dn HDn Hiso Hrr _ Hu); [ | exact En ].
  unfold is_return_node. apply existsb_exists.
  exists (b, Field_return_of_call r, n). split; [ exact Hin | ].
  cbn. apply node_eqb_refl.
Qed.

(* [plain_returns_unused_statement] for the tables of the schedule. *)
Theorem sched_plain_returns_unused_gen (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  valued_unit e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true.
Proof.
  intros Hpu Hpr HS Hvu.
  destruct (sched_plain_reads flag u e T pdc Hpu Hpr HS Hvu)
    as (Dn & HDn & Hrr).
  exact (sched_returns_unused_of_set _ T Dn HS
           (FlambdaReaperUnboxingRefinesWithin11IsolatedProofs
            .plain_unit_isolated flag u e Hpu)
           HDn Hrr).
Qed.

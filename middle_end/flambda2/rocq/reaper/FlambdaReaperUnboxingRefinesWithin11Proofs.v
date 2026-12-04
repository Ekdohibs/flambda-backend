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

(* The proofs of FlambdaReaperUnboxingRefinesWithin11Spec.v. Nothing here
   needs review.

   [dead_set Dn]: the nodes of [Dn] have no alias into them but
   propagates on nodes with no use, no alias on any source into them, no
   parameter or constructor of them, and reads into them only off nodes of
   [Dn] ([dead], the nodes that [dead_read] accepts, is one). By
   induction on [derivable] ([dead_claim_holds]), no alias into a node of
   [Dn] and no sources of it are derived, and its usages are of itself:
   an alias into it is an input alias (there is none), a propagate on a
   node with no use (whose any usage would give it a use), or a read off a
   node of [Dn], whose usages are of itself and which has no constructor,
   or whose sources are derived by no rule.

   [unread_no_usages]: a node that [unread] accepts is no base of a read
   or of a call, and no rule derives an alias from it.

   [ret_claim_holds]: by induction on [derivable], a node of a return of
   a witness with no use has no usages. Its usages are those of a node
   aliased from it ([usages_alias]), which has no use either; with
   [returns_isolated], the alias is derived from a read of a return of a
   call into that node, through a constructor that has the read node as a
   use or a source ([alias_constructor_usage], [alias_accessor_source]).
   The read is into a node with a use (a contradiction), a node of a
   return (the induction), a node that [unread] accepts (no usages), or
   off a node of [Dn], which is no use of a constructor and has no
   sources ([returns_unused_of_set]; [return_reads_ok] gives it with
   [dead]).

   [plain_returns_isolated] is
   FlambdaReaperUnboxingRefinesWithin11IsolatedProofs.plain_unit_isolated;
   [plain_returns_unused] is [returns_unused_of_set] with
   FlambdaReaperUnboxingRefinesWithin11ReadsProofs.plain_reads, whose set
   is the witnesses and the intermediate nodes of the calls made in code
   with no use. The statements of the class follow from those of
   FlambdaReaperUnboxingRefinesWithin10Proofs.v, and the examples are
   computed. *)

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
  FlambdaReaperUnboxingRefinesWithin11ReadsProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation least_holds := least_holds (only parsing).
  Abbreviation least_closed := least_closed (only parsing).
  Abbreviation least_derivable := least_derivable (only parsing).
  Abbreviation check_least_sound := check_least_sound (only parsing).
End LP.
Module W10P.
  Import FlambdaReaperUnboxingRefinesWithin10Proofs.
  Abbreviation plain_read_valued := plain_read_valued (only parsing).
  Abbreviation plain_valued_flow3_refines_cc :=
    plain_valued_flow3_refines_cc (only parsing).
  Abbreviation plain_valued_flow3_observably_local :=
    plain_valued_flow3_observably_local (only parsing).
  Abbreviation plain_valued_flow3_refines_observably :=
    plain_valued_flow3_refines_observably (only parsing).
  Abbreviation plain_valued_never_refines_cc :=
    plain_valued_never_refines_cc (only parsing).
  Abbreviation plain_valued_never_observably_local :=
    plain_valued_never_observably_local (only parsing).
  Abbreviation plain_valued_never_refines_observably :=
    plain_valued_never_refines_observably (only parsing).
End W10P.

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

Section Graph.

Variable F : facts.
Variable T : tables.
Hypothesis Hleast : least_solution (fun _ => false) F T.

Abbreviation G := (graph_of_facts F).
Abbreviation Sol := (solution_of_tables T).
Abbreviation D := (derivable (fun _ => false) G Sol).

Lemma D_holds (a : atom) : D a -> holds Sol a = true.
Proof. exact (LP.least_holds _ F T Hleast a). Qed.

Lemma no_escaping (r : field) (x : node) :
  D (Atom_escaping_field r x) -> False.
Proof. intros Hd. inversion Hd; subst; cbv beta in *; discriminate. Qed.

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

Lemma dead_claim_holds (a : atom) : D a -> dead_claim a.
Proof.
  intros Hd. induction Hd; cbn [dead_claim] in *; try exact I;
    intros Hx; try reflexivity;
    pose proof (HDn _ Hx) as (h1 & h2 & h3 & h4 & h5 & h6 & h7); unfold_rels.
  - (* alias_input *) eauto.
  - (* alias_propagate *)
    match goal with
    | H : derivable _ _ _ (Atom_any_usage ?c),
      Hp : (?c, _, _) ∈ f_propagate F |- _ =>
      pose proof (D_holds _ H) as Hh; pose proof (h2 _ _ Hp) as Hn
    end.
    cbn in Hh.
    pose proof (has_usage_any _ _ _ (LP.least_closed _ F T Hleast) _ Hh)
      as Hu.
    cbn in Hu, Hn. congruence.
  - (* alias_if_any_source *) eauto.
  - (* alias_constructor_usage *)
    match goal with
    | Ha : (_, _, ?bu) ∈ f_accessor F,
      IH : Dn ?bu -> ?b = ?bu,
      Hc : (?b, _, _) ∈ f_constructor F |- _ =>
      pose proof (h7 _ _ Ha) as Hdb; specialize (IH Hdb); subst;
      exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 (HDn _ Hdb))))))
               _ _ Hc)
    end.
  - (* alias_local_constructor_usage *) discriminate.
  - (* alias_parameter_usage *) eauto.
  - (* alias_accessor_source *)
    match goal with
    | Ha : (_, _, ?b) ∈ f_accessor F, IH : Dn ?b -> False |- _ =>
      exact (IH (h7 _ _ Ha))
    end.
  - (* alias_local_accessor_source *) discriminate.
  - (* alias_escaping_reading *) eapply no_escaping; eassumption.
  - (* alias_argument_source *) eauto.
  - (* usages_alias *)
    match goal with
    | IHu : Dn ?x -> ?t = ?x, IHa : Dn ?t -> False |- _ =>
      specialize (IHu Hx); subst; exfalso; exact (IHa Hx)
    end.
  - (* sources_constructor *) eauto.
  - (* sources_parameter *) eauto.
  - (* sources_alias *)
    match goal with
    | IHa : Dn ?t -> False |- _ => exact (IHa Hx)
    end.
Qed.

Lemma dead_no_usages (b x : node) : Dn x -> D (Atom_usages b x) -> b = x.
Proof. intros Hx Hd. exact (dead_claim_holds _ Hd Hx). Qed.

Lemma dead_no_sources (x s : node) : Dn x -> D (Atom_sources x s) -> False.
Proof. intros Hx Hd. exact (dead_claim_holds _ Hd Hx). Qed.

Lemma dead_no_constructor (w : node) (f : field) (fr : node) :
  Dn w -> (w, f, fr) ∈ f_constructor F -> False.
Proof.
  intros Hw Hc.
  exact (proj1 (proj2 (proj2 (proj2 (proj2 (proj2 (HDn _ Hw)))))) _ _ Hc).
Qed.

End Dead.

Lemma unread_no_usages (x u : node) :
  unread F x = true -> D (Atom_usages x u) -> False.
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
  inversion Hd; subst; unfold_rels; [ eauto | eauto | ].
  match goal with
  | H : derivable _ _ _ (Atom_alias _ _) |- _ => inversion H; subst; unfold_rels
  end; try discriminate; try (eapply no_escaping; eassumption); eauto.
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

Lemma ret_claim_holds (a : atom) : D a -> ret_claim a.
Proof.
  destruct iso_parts as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Hd. induction Hd; cbn [ret_claim] in *; try exact I;
    intros Hr Hn; unfold_rels.
  - (* usages_accessor *)
    match goal with
    | H : (_, _, _) ∈ f_accessor F |- _ => rewrite (Ia _ _ _ H) in Hr
    end.
    discriminate Hr.
  - (* usages_argument *)
    match goal with
    | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig2 _ _ _ H) in Hr
    end.
    discriminate Hr.
  - (* usages_alias *)
    match goal with
    | Hal : derivable _ _ _ (Atom_alias ?t ?fr),
      IH : is_return_node F ?t = true -> _ -> False |- _ =>
      rename t into to0; rename fr into fr0; rename Hal into Hal0;
      rename IH into IH0
    end.
    assert (Hnt : s_has_usage Sol to0 = false).
    { destruct (s_has_usage Sol to0) eqn:Et; [ | reflexivity ].
      pose proof (D_holds _ Hal0) as Ha. cbn in Ha.
      pose proof (has_usage_alias _ _ _ (LP.least_closed _ F T Hleast)
                    _ _ Et Ha) as Hf.
      cbn in Hf. cbn in Hn. congruence. }
    cbn in Hnt.
    inversion Hal0; subst; unfold_rels.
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
        Hu0 : derivable _ _ _ (Atom_usages ?b ?bu),
        Ha0 : (_, ?rel, ?bu) ∈ f_accessor F |- _ =>
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | E]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ]
      end.
      * cbn in E. congruence.
      * exact (IH0 E Hnt).
      * eapply unread_no_usages; eassumption.
      * match goal with
        | Hc0 : (?b, _, _) ∈ f_constructor F,
          Hu0 : derivable _ _ _ (Atom_usages ?b ?bu) |- _ =>
          pose proof (dead_no_usages Dn HDn _ _ E Hu0) as Eb; subst;
          exact (dead_no_constructor Dn HDn _ _ _ E Hc0)
        end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_accessor_source *)
      match goal with
      | Hc0 : (?bs, ?rel, _) ∈ f_constructor F,
        Hs0 : derivable _ _ _ (Atom_sources ?b ?bs),
        Ha0 : (_, ?rel, ?b) ∈ f_accessor F |- _ =>
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | E]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ]
      end.
      * cbn in E. congruence.
      * exact (IH0 E Hnt).
      * eapply unread_no_usages; eassumption.
      * eapply (dead_no_sources Dn HDn); eassumption.
    + discriminate.
    + exfalso. eapply no_escaping; eassumption.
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

(* Tables in which a node that the result of a call is read into, with
   no use, has no usages pass [returns_unused_ok]. *)
Lemma returns_unused_of_claims (F : facts) (T : tables) :
  (∀ n y, s_usages (solution_of_tables T) n y = true ->
     is_return_node F n = true ->
     s_has_usage (solution_of_tables T) n = false -> False) ->
  returns_unused_ok F T = true.
Proof.
  intros Hc.
  unfold returns_unused_ok.
  apply forallb_forall. intros [[b relation] n] Hin. cbv beta iota.
  destruct relation; try reflexivity.
  destruct (s_has_usage (solution_of_tables T) n) eqn:En; [ reflexivity | ].
  cbn [orb]. apply forallb_forall. intros [x y] Hxy. cbv beta iota.
  destruct (node_eqb x n) eqn:Ex; [ | reflexivity ]. exfalso.
  apply node_eqb_eq in Ex. subst x.
  apply (Hc n y); [ | | exact En ].
  { change (mem_pair n y (t_usages T) = true). apply mem_pair_In.
    exact Hxy. }
  unfold is_return_node. apply existsb_exists.
  exists (b, Field_return_of_call r, n). split; [ exact Hin | ].
  cbn. apply node_eqb_refl.
Qed.

(* The class of the statements, with a set of nodes that nothing reaches in
   place of [return_reads_ok]. *)
Lemma returns_unused_of_set (F : facts) (T : tables) (Dn : node -> Prop) :
  least_solution (fun _ => false) F T ->
  returns_isolated F = true ->
  dead_set F T Dn ->
  (∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
     s_has_usage (solution_of_tables T) to_ = true
     ∨ is_return_node F to_ = true ∨ unread F to_ = true ∨ Dn w) ->
  returns_unused_ok F T = true.
Proof.
  intros Hleast Hiso HDn Hrr. apply returns_unused_of_claims.
  intros n y Hu.
  exact (ret_claim_holds F T Hleast Dn HDn Hiso Hrr _
           (LP.least_derivable _ F T Hleast (Atom_usages n y) Hu)).
Qed.

Theorem returns_unused_of_reads : returns_unused_of_reads_statement.
Proof.
  intros F T Hleast Hiso Hrr.
  apply (returns_unused_of_set F T (dead F T) Hleast Hiso
           (dead_set_dead F T)).
  exact (rr_parts F T Hrr).
Qed.

Theorem plain_returns_isolated : plain_returns_isolated_statement.
Proof.
  intros flag u e Hpu.
  exact (FlambdaReaperUnboxingRefinesWithin11IsolatedProofs.plain_unit_isolated
           flag u e Hpu).
Qed.

(* ======================================================================== *)
(* The class with the two tests                                             *)
(* ======================================================================== *)

Theorem plain_read_reads : plain_read_reads_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hkept HL Hvu Hiso Hrr.
  exact (W10P.plain_read_valued flag u e T cannot_change pdc Hpu Hcc Hpr
           Hkept HL Hvu (returns_unused_of_reads _ T HL Hiso Hrr)).
Qed.

(* ======================================================================== *)
(* The premise derived                                                      *)
(* ======================================================================== *)

Theorem plain_returns_unused : plain_returns_unused_statement.
Proof.
  intros flag u e T pdc Hpu Hpr HL Hvu.
  destruct (FlambdaReaperUnboxingRefinesWithin11ReadsProofs.plain_reads flag u
              e T pdc Hpu Hpr HL Hvu) as (Dn & HDn & Hrr).
  exact (returns_unused_of_set _ T Dn HL (plain_returns_isolated flag u e Hpu)
           HDn Hrr).
Qed.

Theorem plain_read_valued_least : plain_read_valued_least_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hkept HL Hvu.
  exact (W10P.plain_read_valued flag u e T cannot_change pdc Hpu Hcc Hpr
           Hkept HL Hvu (plain_returns_unused flag u e T pdc Hpu Hpr HL Hvu)).
Qed.

Ltac from_valued_nr thm :=
  intros flag u e T cannot_change dominated to_unbox pdc nr; intros;
  apply (thm flag u e T cannot_change dominated to_unbox pdc nr);
  try assumption; apply (plain_returns_unused flag u e T pdc); assumption.

Ltac from_valued thm :=
  intros flag u e T cannot_change dominated to_unbox pdc; intros;
  apply (thm flag u e T cannot_change dominated to_unbox pdc);
  try assumption; apply (plain_returns_unused flag u e T pdc); assumption.

Theorem plain_least_flow3_refines_cc :
  plain_least_flow3_refines_cc_statement.
Proof. from_valued_nr W10P.plain_valued_flow3_refines_cc. Qed.

Theorem plain_least_flow3_observably_local :
  plain_least_flow3_observably_local_statement.
Proof. from_valued_nr W10P.plain_valued_flow3_observably_local. Qed.

Theorem plain_least_flow3_refines_observably :
  plain_least_flow3_refines_observably_statement.
Proof. from_valued_nr W10P.plain_valued_flow3_refines_observably. Qed.

Theorem plain_least_never_refines_cc :
  plain_least_never_refines_cc_statement.
Proof. from_valued W10P.plain_valued_never_refines_cc. Qed.

Theorem plain_least_never_observably_local :
  plain_least_never_observably_local_statement.
Proof. from_valued W10P.plain_valued_never_observably_local. Qed.

Theorem plain_least_never_refines_observably :
  plain_least_never_refines_observably_statement.
Proof. from_valued W10P.plain_valued_never_refines_observably. Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

Theorem reads_examples : reads_examples_statement.
Proof.
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; [ split; vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Theorem dead_call_example : dead_call_example_statement.
Proof.
  unfold dead_call_example_statement. cbv zeta.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity | ].
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.

Theorem region_kinded_example : region_kinded_example_statement.
Proof.
  unfold region_kinded_example_statement. cbv zeta.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split.
  { unfold plain_no_constants.
    split; [ vm_compute; reflexivity | ].
    split; [ intros id Hid; vm_compute in Hid; discriminate Hid | ].
    split; [ vm_compute; reflexivity | ].
    split; [ vm_compute; reflexivity | ].
    split; [ apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity
           | ].
    vm_compute; reflexivity. }
  split; vm_compute; reflexivity.
Qed.
